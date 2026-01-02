use alloc::{sync::Arc, vec::Vec};

use axfs_ng_vfs::{FileNode, FileNodeOps, VfsResult};
use lru::LruCache;

use super::*;

/// default max page size (128KB / 4KB = 32 pages)
pub const RA_MAX_PAGES: u32 = 32;

/// default min page size (prevent too small IO)
pub const RA_MIN_PAGES: u32 = 2; // Linux VM_MIN_READAHEAD

/// ramp up initial scale factor
const INIT_RA_SCALE: u32 = 4;

/// For small reads (e.g. 4K/16K), avoid scheduling overhead by doing sync-only
/// readahead (no PG_readahead / async prefetch trigger).
const SYNC_ONLY_MAX_REQ_PAGES: u32 = 4;

/// Minimum sync readahead window for small reads.
///
/// This reduces virtio/QEMU small-IO overhead for 4K sequential workloads.
const SMALL_REQ_MIN_RA_PAGES: u32 = 16;

/// ramp up factor for subsequent readahead
const RAMP_UP_SCALE: u32 = 2;

/// Threshold in pages (16KB = 4 * 4KB pages). For requests no larger than this,
/// if the shared bounce buffer is contended, fall back to a private allocation
/// to minimize tail latency.
const PRIVATE_ALLOC_THRESHOLD: u32 = 4;

/// Upper bound for private bounce buffer allocation under contention.
///
/// This is set to the default readahead window size, so the worst-case private
/// allocation is bounded (e.g. 32 pages = 128KB).
const PRIVATE_ALLOC_ON_CONTEND_MAX_PAGES: usize = RA_MAX_PAGES as usize;

pub struct ReadaheadState {
    pub start_pn: u32,
    pub size: u32,
    pub async_size: u32,
    pub prev_pn: u32,
    pub max_pages: u32,
}

impl ReadaheadState {
    /// create an empty readahead state
    pub const fn new(max_pages: u32) -> Self {
        Self {
            start_pn: 0,
            size: 0, // disabled readahead for now
            async_size: 0,
            prev_pn: 0,
            max_pages,
        }
    }

    /// Updates readahead window upon a cache miss, and if it should trigger sync
    /// readahead, returns the sync readahead parameters.

    /// # Returns
    /// - `Some((start_pn, size, pg_readahead_offset))` if readahead should be
    /// triggered, and sync readahead should be submitted.
    /// - `None` if random access is detected, and no readahead should be triggered,
    /// *but* the user requested page should still be submitted for IO.
    pub fn update_window_on_cache_miss(
        &mut self,
        trigger_pn: u32,
        req_size: u32,
    ) -> Option<(u32, u32, u32)> {
        // request size exceeds max page limit
        if req_size > self.max_pages {
            self.start_pn = trigger_pn;
            self.size = self.max_pages;
            self.async_size = self.max_pages - 1; // set the next page as PG_readahead to launch async readahead immediately
            Some((trigger_pn, self.max_pages, self.get_trigger_offset()))
        } else if trigger_pn == self.prev_pn + 1 || trigger_pn == self.prev_pn // sequential access, even though the PG_readahead flag was missed
            || trigger_pn == 0
        // first access
        {
            self.start_pn = trigger_pn;
            let new_size = Self::init_ra_size(req_size, self.max_pages);
            // NOTE: why ramping up aggressively may cause lower speed?
            // if self.size > 0 {
            //     new_size = new_size.saturating_mul(RAMP_UP_SCALE).min(self.max_pages);
            // }
            self.size = new_size;
            if req_size <= SYNC_ONLY_MAX_REQ_PAGES {
                // Sync-only: don't set PG_readahead so we won't spawn/yield per 4K op.
                self.async_size = 0;
            } else {
                self.async_size = new_size - req_size;
            }
            Some((trigger_pn, new_size, self.get_trigger_offset()))
        }
        // else if trigger_pn >= self.start_pn && trigger_pn < self.start_pn + self.size {
        //     // TODO: add thrashing detection here
        // self.start_pn = trigger_pn;
        // }
        else {
            self.start_pn = trigger_pn;
            // random access, reset readahead window
            self.size = 0;
            self.async_size = 0;
            None
        }
    }

    /// hit PG_readahead, prepare window for upcoming async prefetch,
    /// async prefetch will be triggered at once after this function call.
    pub fn update_window_for_async(&mut self) {
        //  new window starts from previous one's next page
        self.start_pn = self.start_pn.saturating_add(self.size);
        let mut new_size = self.size.saturating_mul(RAMP_UP_SCALE);
        new_size = new_size.min(self.max_pages);
        self.size = new_size;
        // keep full pipline
        self.async_size = new_size;
    }

    /// get PG_readahead offset for async prefetch
    /// formula: start + size - async_size
    pub const fn get_trigger_offset(&self) -> u32 {
        if self.size == 0 || self.async_size == 0 {
            return u32::MAX;
        }
        self.start_pn + self.size - self.async_size
    }

    /// update history after the whole read request is processed
    pub const fn update_history(&mut self, last_read_pn: u32) {
        self.prev_pn = last_read_pn;
    }

    /// create initial readahead size based on request size
    const fn init_ra_size(req_size: u32, max_pages: u32) -> u32 {
        let mut size = req_size.saturating_mul(INIT_RA_SCALE);
        if req_size <= SYNC_ONLY_MAX_REQ_PAGES && size < SMALL_REQ_MIN_RA_PAGES {
            size = SMALL_REQ_MIN_RA_PAGES;
        }
        if size < RA_MIN_PAGES {
            size = RA_MIN_PAGES;
        } else if size > max_pages {
            size = max_pages;
        }
        size
    }
}

pub(super) trait Readahead {
    /// find page from cache
    /// # Returns
    /// - `Some` if cache hit, along with [PageCache] mut reference and `Some((start_pn, size, pg_readahead_offset))` if PG_readahead flag is found
    /// - `None` if cache miss
    fn find_page_from_cache<'a>(
        &self,
        caches: &'a mut LruCache<u32, PageCache>,
        pn: u32,
    ) -> Option<(&'a mut PageCache, Option<(u32, u32, u32)>)>;

    fn with_prefetch(
        &self,
        range: Range<u64>,
        write_buffer_callback: impl FnMut(usize, &mut PageCache, Range<usize>) -> VfsResult<usize>,
    ) -> VfsResult<usize>;
}

impl Readahead for CachedFile {
    fn find_page_from_cache<'a>(
        &self,
        caches: &'a mut LruCache<u32, PageCache>,
        pn: u32,
    ) -> Option<(&'a mut PageCache, Option<(u32, u32, u32)>)> {
        caches.get_mut(&pn).map(|cache| {
            return (cache, None);
            // cache hit
            // TODO: currently, introduce readahead seems dragging down the performance
            let mut new_pg_pn = None;
            if cache.pg_readahead {
                // find PG_readahead flag, clear the flag and prepare for async prefetch
                cache.pg_readahead = false;
                let mut ra = self.ra_state.lock();
                if ra.size > 0 {
                    ra.update_window_for_async();
                    new_pg_pn = Some((ra.start_pn, ra.size, ra.get_trigger_offset()));
                }
            }
            (cache, new_pg_pn)
        })
    }

    fn with_prefetch(
        &self,
        range: Range<u64>,
        mut write_buffer_callback: impl FnMut(usize, &mut PageCache, Range<usize>) -> VfsResult<usize>,
    ) -> VfsResult<usize> {
        let file = self.inner.entry().as_file()?;
        let mut read_len = 0usize;
        let start_page = (range.start / PAGE_SIZE as u64) as u32;
        let end_page = range.end.div_ceil(PAGE_SIZE as u64) as u32;
        let req_size = end_page - start_page;
        let mut page_offset = (range.start % PAGE_SIZE as u64) as usize;
        for pn in start_page..end_page {
            let page_start = pn as u64 * PAGE_SIZE as u64;

            let mut pending = None;
            let mut async_prefetch_info = None;
            let mut cache_miss = false;
            // Cache lookup path: if we hit a pending placeholder, wait for
            // the in-flight IO to complete before reading page data.
            // Use a bounded wait to avoid hanging forever under SMP contention.
            {
                let mut guard = self.shared.page_cache.lock();
                if let Some((page, async_readahead)) = self.find_page_from_cache(&mut guard, pn) {
                    async_prefetch_info = async_readahead;
                    if page.pending.is_none() {
                        // cache hit, write back to user buffer immediately
                        read_len = write_buffer_callback(
                            read_len,
                            page,
                            page_offset..(range.end - page_start).min(PAGE_SIZE as u64) as usize,
                        )?;
                        // error!("cache hit at pn={pn}");
                    } else {
                        pending = page.pending.clone();
                    }
                } else {
                    cache_miss = true;
                }
            }

            if cache_miss {
                if let Some((start_pn, size, pg_readahead)) = self
                    .ra_state
                    .lock()
                    .update_window_on_cache_miss(pn, req_size)
                {
                    // readahead should be triggered
                    // warn!(
                    //     "cache miss, sync prefetch pn={} size={} pg_flag={}",
                    //     start_pn, size, pg_readahead
                    // );
                    readahead::io_submit(
                        &self.shared,
                        file,
                        self.in_memory,
                        start_pn,
                        size,
                        pg_readahead,
                    )?;
                } else {
                    // warn!("random access detacted at pn={}", pn);
                    readahead::io_submit(&self.shared, file, self.in_memory, pn, 1, u32::MAX)?;
                };
                let mut guard = self.shared.page_cache.lock();
                let page = guard
                    .get_mut(&pn)
                    .expect("sync readahead error, this should never happened.");
                read_len = write_buffer_callback(
                    read_len,
                    page,
                    page_offset..(range.end - page_start).min(PAGE_SIZE as u64) as usize,
                )?;
                page_offset = 0;
                continue;
            }

            if pending.is_some() {
                // error!("meets pending page at pn={pn}");
                // Wait for the requested page to become available (may be filled by this task
                // or another coalesced in-flight IO).
                let pending_page = pending.unwrap();
                pending_page.wait();
                let mut guard = self.shared.page_cache.lock();
                let page = guard
                    .get_mut(&pn)
                    .expect("pending page read error, this should never happened.");
                read_len = write_buffer_callback(
                    read_len,
                    page,
                    page_offset..(range.end - page_start).min(PAGE_SIZE as u64) as usize,
                )?;
            }

            if async_prefetch_info.is_some() && req_size <= RA_MAX_PAGES {
                // trigger async readahead
                let (start_pn, size, pg_readahead_offset) = async_prefetch_info.unwrap();
                let shared = self.shared.clone();
                let file = file.inner().clone();
                let in_memory = self.in_memory;

                // TODO: currently async prefetch's performance is terrible,
                // maybe IO device implementation holds a lock?  Or async
                // io_submit window is misculculated causing too many small
                // io_submit calls?

                axtask::spawn(move || {
                    // error!(
                    //     "async prefetch launched, pn={} size={} pg_flag={}",
                    //     start_pn, size, pg_readahead_offset
                    // );
                    let _ = readahead::async_prefetch(
                        shared,
                        file,
                        in_memory,
                        start_pn,
                        size,
                        pg_readahead_offset,
                    );
                });
                // On single-core / cooperative scheduling, this prevents the background
                // prefetch task from being starved (and leaving inflight pages pending).
                axtask::yield_now();
            }
            page_offset = 0;
        }

        self.ra_state.lock().update_history(end_page - 1);
        Ok(read_len)
    }
}

pub fn async_prefetch(
    cache_shared: Arc<CachedFileShared>,
    file: Arc<dyn FileNodeOps>,
    in_memory: bool,
    start_pn: u32,
    size: u32,
    async_pg_pn: u32,
) -> VfsResult<()> {
    let file = FileNode::new(file);
    io_submit(&cache_shared, &file, in_memory, start_pn, size, async_pg_pn)
}

pub fn io_submit(
    cache_shared: &CachedFileShared,
    file: &FileNode,
    in_memory: bool,
    start_pn: u32,
    size: u32,
    async_pg_pn: u32,
) -> VfsResult<()> {
    // 1) Insert pending placeholders into the page cache.
    // Only pages inserted into `owned` will be filled by this call.
    let mut owned: Vec<(u32, Arc<PendingPage>)> = Vec::new();
    {
        let mut caches = cache_shared.page_cache.lock();
        if in_memory {
            // In-memory file: populate cache with zeros, no device IO.
            for pn in start_pn..(start_pn + size) {
                if let Some(page) = caches.get_mut(&pn) {
                    if pn == async_pg_pn {
                        page.pg_readahead = true;
                    }
                    continue;
                }
                let mut page = PageCache::new()?;
                if pn == async_pg_pn {
                    page.pg_readahead = true;
                }
                page.data().fill(0);
                caches.put(pn, page);
            }
            return Ok(());
        }

        // insert pending pages into lruCache
        for pn in start_pn..(start_pn + size) {
            if let Some(existing) = caches.get_mut(&pn) {
                // if existing.pending.is_loading() {
                //     warn!(
                //         "Readahead found existing pending page at pn={pn}, skipping duplicate \
                //          readahead submission.",
                //     );
                // }
                if pn == async_pg_pn {
                    existing.pg_readahead = true;
                }
                continue;
            }

            if caches.len() == caches.cap().get()
                && let Some((evict_pn, mut evict_page)) = caches.pop_lru()
            {
                if evict_page.pending.is_some() {
                    warn!(
                        "Readahead eviction encountered pending page at pn={evict_pn}, skipping \
                         eviction, and this should never happened in pure sequential readahead."
                    );
                } else {
                    // Cache is full: evict a non-pending page. Pending pages must not be evicted,
                    // otherwise waiters may observe missing pages / incorrect data.
                    // drop(caches);
                    cache_shared.evict_cache(file, evict_pn, &mut evict_page)?;
                    // caches = cache_shared.page_cache.lock();
                }
            }

            let pending = cache_shared.alloc_pending();
            let mut page = PageCache::new_pending(pending.clone())?;
            if async_pg_pn == pn {
                page.pg_readahead = true;
            }
            caches.put(pn, page);
            owned.push((pn, pending));
        }
    }

    if owned.is_empty() {
        return Ok(());
    }

    // axtask::yield_now();
    let first_pn = owned.first().unwrap().0;
    let last_pn = owned.last().unwrap().0;
    let span_pages = (last_pn - first_pn + 1) as usize;

    // 2) IO worker: does lock-free device read and then fills the page cache.
    let io_worker = |bounce_buffer: &mut [u8]| -> VfsResult<()> {
        file.read_at(bounce_buffer, first_pn as u64 * PAGE_SIZE as u64)?;

        let mut caches = cache_shared.page_cache.lock();
        for &(pn, _) in &owned {
            let offset = (pn - first_pn) as usize * PAGE_SIZE;

            if let Some(page) = caches.get_mut(&pn) {
                // Pending page is found in the lruCache, which is the most case
                // page.pending.reset_ok();
                page.pending = None;
                page.data()
                    .copy_from_slice(&bounce_buffer[offset..offset + PAGE_SIZE]);
            } else {
                warn!("Pending page not found in cache during readahead.");
                // pending page had been evicted perhaps
                let mut page = PageCache::new()?;
                if pn == async_pg_pn {
                    page.pg_readahead = true;
                }
                page.data()
                    .copy_from_slice(&bounce_buffer[offset..offset + PAGE_SIZE]);
                if caches.len() == caches.cap().get()
                    && let Some((evict_pn, mut evict_page)) = caches.pop_lru()
                {
                    // drop(caches);
                    cache_shared.evict_cache(file, evict_pn, &mut evict_page)?;
                    // caches = cache_shared.page_cache.lock();
                }
                caches.put(pn, page);
            };
        }
        Ok(())
    };

    // 3) Hybrid strategy: prefer shared buffer; under contention, allocate a bounded
    // private buffer to avoid serializing foreground reads with background prefetch.
    unsafe {
        if let Some(mut guard) = cache_shared.bounce_buffer.try_lock() {
            // Fast path: reuse shared buffer (no allocation).
            let bounce_buffer = guard
                .as_mut_slice()
                .get_unchecked_mut(0..span_pages * PAGE_SIZE);
            io_worker(bounce_buffer)
        } else if span_pages <= PRIVATE_ALLOC_THRESHOLD as usize {
            // Small request: allocate private buffer to avoid queuing/yield overhead.
            let mut bounce_buffer = Vec::with_capacity(span_pages * PAGE_SIZE);
            bounce_buffer.set_len(span_pages * PAGE_SIZE);
            io_worker(bounce_buffer.as_mut_slice())
        } else if span_pages <= PRIVATE_ALLOC_ON_CONTEND_MAX_PAGES {
            // Contended: keep memory bounded but avoid blocking behind other IO.
            let mut bounce_buffer = Vec::with_capacity(span_pages * PAGE_SIZE);
            bounce_buffer.set_len(span_pages * PAGE_SIZE);
            io_worker(bounce_buffer.as_mut_slice())
        } else {
            // Large request: wait for the shared buffer to avoid large allocations.
            let mut guard = cache_shared.bounce_buffer.lock();
            let bounce_buffer = guard
                .as_mut_slice()
                .get_unchecked_mut(0..span_pages * PAGE_SIZE);
            io_worker(bounce_buffer)
        }?;

        for (_, pending) in owned {
            pending.complete_ok();
            cache_shared.recycle_pending(pending);
        }
        Ok(())
    }
}

pub(super) struct PendingPage {
    wq: axtask::WaitQueue,
}

impl PendingPage {
    pub(super) fn new() -> Self {
        Self {
            wq: axtask::WaitQueue::new(),
        }
    }

    pub(super) fn complete_ok(&self) {
        self.wq.notify_all(false);
    }

    /// Wait until the page is ready, but don't block forever.
    ///
    /// Returns `Ok(true)` if timed out.
    fn wait(&self) {
        // self.wq.wait_until(|| !self.is_loading());
        self.wq.wait();
    }
}
