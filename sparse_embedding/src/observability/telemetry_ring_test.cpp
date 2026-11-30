#include "sparse_embedding/src/observability/diagnostic_sink.hpp"
#include "sparse_embedding/src/observability/telemetry_ring.hpp"

#include <atomic>
#include <chrono>
#include <fcntl.h>
#include <signal.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace {

std::atomic<uint64_t> consumed_count{0};
std::atomic<uint64_t> consumed_key{0};

bool record_diagnostic(const se::DiagnosticEvent &event) noexcept {
  consumed_key.store(event.key, std::memory_order_relaxed);
  consumed_count.fetch_add(1, std::memory_order_release);
  return true;
}

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

bool sigpipe_blocked() {
  sigset_t mask;
  require(pthread_sigmask(SIG_SETMASK, nullptr, &mask) == 0,
          "failed to inspect signal mask");
  return sigismember(&mask, SIGPIPE) == 1;
}

class ScopedStderrRedirect {
public:
  explicit ScopedStderrRedirect(int target_fd)
      : saved_stderr_(dup(STDERR_FILENO)) {
    require(saved_stderr_ >= 0, "failed to save stderr");
    require(dup2(target_fd, STDERR_FILENO) >= 0, "failed to redirect stderr");
  }

  ~ScopedStderrRedirect() {
    dup2(saved_stderr_, STDERR_FILENO);
    close(saved_stderr_);
  }

  ScopedStderrRedirect(const ScopedStderrRedirect &) = delete;
  ScopedStderrRedirect &operator=(const ScopedStderrRedirect &) = delete;

private:
  int saved_stderr_;
};

} // namespace

int main() {
  consumed_count.store(0, std::memory_order_relaxed);
  consumed_key.store(0, std::memory_order_relaxed);
  {
    se::TelemetryRing ring(8, std::nullopt, &record_diagnostic);
    ring.start();
    require(ring.try_publish_diagnostic(
                {se::DiagnosticKind::kOptimizerLocatorRevalidation, 42}),
            "diagnostic event was not published");
    for (size_t attempt = 0;
         attempt < 1000 && consumed_count.load(std::memory_order_acquire) == 0;
         ++attempt)
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    require(consumed_count.load(std::memory_order_acquire) == 1,
            "diagnostic event was not consumed asynchronously");
    require(consumed_key.load(std::memory_order_relaxed) == 42,
            "diagnostic event key was corrupted");
    ring.stop();
  }

  {
    se::TelemetryRing draining_ring(8, std::nullopt, &record_diagnostic);
    draining_ring.start();
    require(draining_ring.try_publish_diagnostic(
                {se::DiagnosticKind::kOptimizerLocatorRevalidation, 84}),
            "drain test diagnostic event was not published");
    draining_ring.stop();
    require(consumed_count.load(std::memory_order_acquire) == 2,
            "ring stop did not drain a published diagnostic event");
    require(consumed_key.load(std::memory_order_relaxed) == 84,
            "drained diagnostic event key was corrupted");
  }

  se::TelemetryRing full_ring(2, std::nullopt, &record_diagnostic);
  require(full_ring.try_publish_diagnostic(
              {se::DiagnosticKind::kOptimizerLocatorRevalidation, 1}),
          "first bounded diagnostic event was rejected");
  require(full_ring.try_publish_diagnostic(
              {se::DiagnosticKind::kOptimizerLocatorRevalidation, 2}),
          "second bounded diagnostic event was rejected");
  require(!full_ring.try_publish_diagnostic(
              {se::DiagnosticKind::kOptimizerLocatorRevalidation, 3}),
          "full diagnostic ring blocked instead of dropping");
  require(full_ring.dropped_diagnostic_events() == 1,
          "diagnostic drop counter was not incremented");

  {
    int pipe_fds[2];
    require(pipe(pipe_fds) == 0, "failed to create stderr test pipe");
    const int pipe_capacity = fcntl(pipe_fds[1], F_GETPIPE_SZ);
    require(pipe_capacity > 0, "failed to read stderr test pipe capacity");
    std::string full_pipe(static_cast<size_t>(pipe_capacity), 'x');
    require(write(pipe_fds[1], full_pipe.data(), full_pipe.size()) ==
                pipe_capacity,
            "failed to fill stderr test pipe");
    {
      ScopedStderrRedirect redirect(pipe_fds[1]);
      const bool was_blocked = sigpipe_blocked();
      require(se::write_first_spill_warning() ==
                  se::SpillWarningStatus::kDropped,
              "full stderr pipe unexpectedly accepted warning");
      require(sigpipe_blocked() == was_blocked,
              "spill warning changed SIGPIPE mask");
    }
    close(pipe_fds[0]);
    close(pipe_fds[1]);
  }

  {
    struct sigaction default_sigpipe {};
    struct sigaction previous_sigpipe {};
    default_sigpipe.sa_handler = SIG_DFL;
    sigemptyset(&default_sigpipe.sa_mask);
    require(sigaction(SIGPIPE, &default_sigpipe, &previous_sigpipe) == 0,
            "failed to set SIGPIPE to SIG_DFL");

    int broken_pipe[2];
    require(pipe(broken_pipe) == 0, "failed to create broken stderr pipe");
    close(broken_pipe[0]);
    {
      ScopedStderrRedirect redirect(broken_pipe[1]);
      close(broken_pipe[1]);
      const bool was_blocked = sigpipe_blocked();
      require(se::write_first_spill_warning() ==
                  se::SpillWarningStatus::kDropped,
              "broken stderr pipe unexpectedly accepted warning");
      require(sigpipe_blocked() == was_blocked,
              "broken pipe warning changed SIGPIPE mask");
      sigset_t pending_signals;
      require(sigpending(&pending_signals) == 0 &&
                  sigismember(&pending_signals, SIGPIPE) == 0,
              "broken pipe warning left SIGPIPE pending");
    }
    require(sigaction(SIGPIPE, &previous_sigpipe, nullptr) == 0,
            "failed to restore SIGPIPE handler");
  }

  {
    int sockets[2];
    require(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0,
            "failed to create stderr test socketpair");
    {
      ScopedStderrRedirect redirect(sockets[1]);
      require(se::write_first_spill_warning() ==
                  se::SpillWarningStatus::kWritten,
              "open stderr socket rejected warning");
      char buffer[256]{};
      const ssize_t read_bytes = read(sockets[0], buffer, sizeof(buffer));
      require(read_bytes > 0 &&
                  std::string_view(buffer, static_cast<size_t>(read_bytes))
                          .find("SparseEmbeddingSpillWarning") !=
                      std::string_view::npos,
              "stderr socket did not receive spill warning");
      close(sockets[0]);
      require(se::write_first_spill_warning() ==
                  se::SpillWarningStatus::kDropped,
              "closed stderr socket unexpectedly accepted warning");
    }
    close(sockets[1]);
  }

  {
    char file_template[] = "/tmp/telemetry_ring_stderr_XXXXXX";
    const int file_fd = mkstemp(file_template);
    require(file_fd >= 0, "failed to create temporary regular stderr file");
    unlink(file_template);
    {
      ScopedStderrRedirect redirect(file_fd);
      require(se::write_first_spill_warning() ==
                  se::SpillWarningStatus::kUnsupportedDestination,
              "regular file stderr did not report unsupported destination");
      se::TelemetryRing regular_file_ring(4, std::nullopt,
                                          &se::write_diagnostic_to_clog);
      regular_file_ring.start();
      require(regular_file_ring.try_publish_diagnostic(
                  {se::DiagnosticKind::kFirstSpill}),
              "failed to publish first spill diagnostic for regular file");
      regular_file_ring.stop();
      require(regular_file_ring.dropped_diagnostic_events() == 0,
              "regular file stderr counted suppressed warning as dropped");
      struct stat st {};
      require(fstat(file_fd, &st) == 0 && st.st_size == 0,
              "regular file stderr unexpectedly received spill warning");
    }
    close(file_fd);
  }
}
