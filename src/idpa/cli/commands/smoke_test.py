import typer


def smoke_test(ctx: typer.Context) -> None:
    """
    Runs K0 once with one seed through the whole pipeline.
    """
    from idpa.experiments import run_smoke_test

    run_smoke_test(ctx.obj)
