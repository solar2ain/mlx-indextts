"""Run the real CLI against one resident inference engine in an isolated process."""

import gc
import json
import sys
import traceback

from mlx_indextts import cli
from mlx_indextts.performance import configure_mlx_runtime

DONE = "mlx-indextts-job:"


class ResidentEngine:
    def __init__(self):
        self.key = None
        self.engine = None

    def __call__(self, version, model, options, progress):
        load_options = {name: value for name, value in options.items() if name != "cache_limit_gb" and value is not None}
        key = (version, model, load_options)
        if self.engine is not None and self.key == key:
            configure_mlx_runtime(memory_limit_gb=0, cache_limit_gb=options.get("cache_limit_gb"))
            print(f"Reusing resident IndexTTS {version}", flush=True)
            return self.engine
        if self.engine is not None:
            import mlx.core as mx

            self.engine = None
            self.key = None
            gc.collect()
            mx.clear_cache()
        self.engine = cli.load_engine(version, model, options, progress)
        self.key = key
        return self.engine


def main():
    engine = ResidentEngine()
    for line in sys.stdin:
        job, argv = json.loads(line)
        code = 0
        try:
            cli.main(argv, load_model=engine)
        except SystemExit as exc:
            code = exc.code or 0
        except Exception:
            traceback.print_exc()
            code = 1
        loaded = int(engine.engine is not None)
        if loaded:
            import mlx.core as mx

            mx.clear_cache()
            if "--verbose" in argv:
                active = mx.get_active_memory() / 2**30
                print(f"Resident MLX after job: {active:.2f} GiB active", flush=True)
        print(f"\n{DONE}{job}:{code}:{loaded}", flush=True)


if __name__ == "__main__":
    main()
