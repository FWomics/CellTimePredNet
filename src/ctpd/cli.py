"""One JSON configuration per command, calling the public Python functions."""
import argparse
import json
from pathlib import Path


def main():
    from . import prepare, split, fit_scvi, attach_times, train, infer, aggregate, evaluate, tl, pl
    commands = {"prepare": prepare, "split": split, "fit-scvi": fit_scvi, "train": train,
                "infer": infer, "aggregate": aggregate, "evaluate": evaluate, "ridge": pl.ridge,
                "gene-programs": tl.gene_programs, "modules": tl.modules,
                "plot-gene-programs": pl.gene_programs, "plot-modules": pl.modules, "attach-times": attach_times}
    parser = argparse.ArgumentParser(description="CTPD: run a public workflow function with JSON keyword arguments")
    parser.add_argument("command", choices=commands)
    parser.add_argument("config", type=Path, help="JSON object containing keyword arguments for this command")
    args = parser.parse_args()
    kwargs = json.loads(args.config.read_text())
    if not isinstance(kwargs, dict):
        parser.error("Configuration must be a JSON object")
    if args.command == "split":
        output = kwargs.pop("output_csv")
        if Path(output).exists():
            raise FileExistsError(output)
        commands[args.command](**kwargs).to_csv(output, index=False)
        print(output)
    else:
        result = commands[args.command](**kwargs)
        if isinstance(result, dict):
            print(json.dumps(result, indent=2))
        elif isinstance(result, Path):
            print(result)


if __name__ == "__main__":
    main()
