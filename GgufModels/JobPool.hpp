#pragma once
// From score-addon-onnx (OnnxModels/JobPool.hpp), unchanged but for its namespace
// and includes, so that both language model nodes behave alike.
// Lock-free recycling pool for the worker inference jobs.
//
// score::TaskPool's queue element is a smallfun::function<void(), 128>; the
// posted lambda already captures ~32 bytes of context, so a worker job passed
// by value must stay under ~90 bytes — our InferJob structs (with their staged
// input vectors and recurrent-state buffers) are several times that. Instead
// the job lives on the heap and only a unique_ptr (8 bytes) travels through
// the queue.
//
// To keep request() RT-clean on the DSP thread, jobs are recycled through
// ossia::object_pool (ossia/detail/buffer_pool.hpp), which is backed by the
// lock-free moodycamel mpmc_queue: acquire() is a lock-free dequeue and the
// recycled job's internal vectors keep their capacity, so the steady state
// allocates nothing. The cold path (empty pool -> make_unique) matches the
// first-frame allocation profile we already have. release() happens on the
// worker thread once work() has moved the results out, or, for a job that
// carries its results back (Audio / Sequence Processor), on the processing
// thread after they were swapped in: a lock-free enqueue, and the buffers stay
// in the job instead of being freed there.
//
// The pool type is libossia's ossia::object_pool.
#include <ossia/detail/buffer_pool.hpp>

#include <memory>

namespace Gguf
{
template <typename Job>
struct JobPool
{
  ossia::object_pool<std::unique_ptr<Job>> pool;

  std::unique_ptr<Job> acquire()
  {
    auto j = pool.acquire();
    if(!j)
      j = std::make_unique<Job>();
    return j;
  }

  void release(std::unique_ptr<Job> j)
  {
    if(j)
      pool.release(std::move(j));
  }

  static JobPool& instance()
  {
    static JobPool p;
    return p;
  }
};
}
