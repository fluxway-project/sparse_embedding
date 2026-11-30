#pragma once

#include <cerrno>
#include <cstdint>
#include <exception>
#include <fcntl.h>
#include <iostream>
#include <signal.h>
#include <string_view>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#include "sparse_embedding/src/observability/diagnostic_event.hpp"

namespace se {

enum class SpillWarningStatus : uint8_t {
  kWritten,
  kUnsupportedDestination,
  kDropped,
};

inline SpillWarningStatus write_first_spill_warning() noexcept {
  static constexpr std::string_view message =
      "SparseEmbeddingSpillWarning: embedding pages are using file-backed "
      "storage\n";
  struct stat destination {};
  if (fstat(STDERR_FILENO, &destination) != 0) [[unlikely]]
    return SpillWarningStatus::kDropped;
  ssize_t written = -1;
  if (S_ISFIFO(destination.st_mode)) {
    sigset_t signals;
    sigset_t previous_signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGPIPE);
    if (pthread_sigmask(SIG_BLOCK, &signals, &previous_signals) != 0)
        [[unlikely]]
      return SpillWarningStatus::kDropped;
    sigset_t pending_before;
    sigemptyset(&pending_before);
    const bool had_pending = sigpending(&pending_before) == 0 &&
                             sigismember(&pending_before, SIGPIPE) == 1;
    iovec buffer{const_cast<char *>(message.data()), message.size()};
    written = vmsplice(STDERR_FILENO, &buffer, 1, SPLICE_F_NONBLOCK);
    if (written < 0 && errno == EPIPE && !had_pending) [[unlikely]] {
      struct timespec zero_timeout {};
      while (sigtimedwait(&signals, nullptr, &zero_timeout) < 0 &&
             errno == EINTR) {
      }
    }
    if (pthread_sigmask(SIG_SETMASK, &previous_signals, nullptr) != 0)
        [[unlikely]]
      return SpillWarningStatus::kDropped;
  } else if (S_ISSOCK(destination.st_mode)) {
    written = send(STDERR_FILENO, message.data(), message.size(),
                   MSG_DONTWAIT | MSG_NOSIGNAL);
  } else {
    return SpillWarningStatus::kUnsupportedDestination;
  }
  return written == static_cast<ssize_t>(message.size())
             ? SpillWarningStatus::kWritten
             : SpillWarningStatus::kDropped;
}

inline bool write_diagnostic_to_clog(const DiagnosticEvent &event) noexcept {
  if (event.kind == DiagnosticKind::kFirstSpill)
    return write_first_spill_warning() != SpillWarningStatus::kDropped;
  if (event.kind != DiagnosticKind::kOptimizerLocatorRevalidation) [[unlikely]]
    std::terminate();
  std::clog << "SparseEmbedding: optimizer locator revalidation failed; "
               "the affected erased gradient was discarded key="
            << event.key << '\n';
  return static_cast<bool>(std::clog);
}

} // namespace se
