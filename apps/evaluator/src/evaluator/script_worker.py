"""仅由 script_metrics 以隔离解释器启动；不导入应用或密钥配置。"""

from __future__ import annotations

import contextlib
import json
import sys
from typing import Any


class Discard:
    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        pass


def main() -> None:
    try:
        payload = json.load(sys.stdin)
        namespace: dict[str, Any] = {}
        with contextlib.redirect_stdout(Discard()), contextlib.redirect_stderr(Discard()):
            exec(compile(payload["code"], "<user-metric>", "exec"), namespace)
            value = namespace["score"](
                payload["prediction"],
                payload["reference"],
                payload["sample"],
            )
        print(json.dumps({"score": value}, allow_nan=False))
    except BaseException as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {str(exc)[:300]}"}))


if __name__ == "__main__":
    main()
