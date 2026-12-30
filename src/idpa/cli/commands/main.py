from typing import Annotated

import typer


def main(
    ctx: typer.Context,
    variant_ids: Annotated[
        list[int] | None,
        typer.Option(
            "--variant",
            "-v",
            min=0,
            help="Variant IDs to train. Repeat to select multiple variants.",
        ),
    ] = None,
    epochs: Annotated[
        int,
        typer.Option(
            "--epochs",
            "-e",
            min=1,
            help="Number of training epochs.",
        ),
    ] = 30,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            "-o",
            help="Overwrite existing results.",
        ),
    ] = False,
) -> None:
    """
    Runs the main experiment.
    """
    from idpa.experiments import run_main

    run_main(ctx.obj, variant_ids=variant_ids, epochs=epochs, overwrite=overwrite)
