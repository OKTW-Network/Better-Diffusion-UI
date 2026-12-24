"""Print one architecture's entry for CALIBRATIONS in pipelines/cache.py; needs the model and a GPU.

cd backend && uv run python ../scripts/calibrate_cache.py krea2
"""

import argparse
import logging

from better_diffusion_ui import architectures, engine, models, settings


class _Reporter:
    def __getattr__(self, _name):
        return lambda *_args, **_kwargs: None

    def cancelled(self) -> bool:
        return False


def local_components(arch: str, model: str | None = None) -> dict[str, str]:
    if model is not None:
        return local_components(arch) | {architectures.ARCHITECTURES[arch].slots[0].key: model}
    files = models.catalog().files
    picked = {}
    for slot in architectures.ARCHITECTURES[arch].slots:
        local = files.get(slot.folder, [])
        name = next((f for f in slot.default_files if f in local), local[0] if local and slot.required else None)
        if name is not None:
            picked[slot.key] = name
        elif slot.required:
            raise SystemExit(f"{arch}: no local file for {slot.label}")
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=architectures.ARCHITECTURES)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--model", help="file name to use instead of the default, e.g. one that predicts v")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("better_diffusion_ui.pipelines.calibration").setLevel(logging.INFO)

    info = architectures.ARCHITECTURES[args.arch]
    params = models.GenerateParams(
        architecture=args.arch, components=local_components(args.arch, args.model), prompt="-", sampler="Euler",
        width=args.size, height=args.size, steps=info.default_steps, cfg=info.default_cfg,
    )  # fmt: skip
    s = settings.load().model_copy(update={"cpu_offload": "streaming"})  # fits any architecture; same outputs
    fitted = engine.calibrate(params, _Reporter(), s)
    rounded = lambda values: tuple(float(f"{v:.4g}") for v in values)
    print(f'"{args.arch}": Calibration(')
    for value in (
        rounded(fitted.poly),
        rounded(fitted.reach),
        rounded(fitted.power),
        tuple(map(rounded, fitted.drift)),
    ):
        print(f"    {value},")
    print("),")


if __name__ == "__main__":
    main()
