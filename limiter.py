"""Counts requests per address in memory. Enough for one server, without a database."""
import time
from collections import deque


class Limiter:
    def __init__(self, most=60, seconds=60, now=time.monotonic):
        self.most, self.seconds, self.now, self.calls = most, seconds, now, {}

    def wait_for(self, key):
        """Return 0 when the request may go on, or the seconds to wait."""
        now = self.now()
        if len(self.calls) > 10_000:
            self.calls = {name: calls for name, calls in self.calls.items() if calls[-1] > now - self.seconds}
        calls = self.calls.setdefault(key, deque())
        while calls and calls[0] <= now - self.seconds:
            calls.popleft()
        if len(calls) >= self.most:
            return max(1, round(calls[0] + self.seconds - now))
        calls.append(now)
        return 0
