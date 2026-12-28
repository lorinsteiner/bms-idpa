from typing import Annotated

import typer

from idpa.cli.commands.dev import dev
from idpa.cli.commands.main import main
from idpa.cli.commands.pilot import pilot
from idpa.cli.commands.prepare_data import prepare_data
from idpa.cli.commands.smoke_test import smoke_test
from idpa.cli.commands.test import test
from idpa.experiments.shared.settings import DeviceType, resolve_device
from idpa.lib.dev import IS_DEV

app = typer.Typer()


@app.callback()
def configure(
    ctx: typer.Context,
    device: Annotated[
        DeviceType,
        typer.Option(
            "--device",
            "-d",
            case_sensitive=False,
            help="Device to run on: cuda, mps, cpu, or auto (first available).",
        ),
    ] = DeviceType.CPU,
) -> None:
    try:
        ctx.obj = resolve_device(device)
    except ValueError as exception:
        raise typer.BadParameter(str(exception), param_hint="--device") from exception


app.command()(main)
app.command()(pilot)
app.command()(prepare_data)
app.command()(smoke_test)

if IS_DEV:
    app.command()(dev)
    app.command(
        context_settings={"allow_extra_args": True, "ignore_unknown_options": True}
    )(test)
