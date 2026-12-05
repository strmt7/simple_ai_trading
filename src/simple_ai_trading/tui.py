"""Textual-based terminal UI for operator workflows."""

from __future__ import annotations

import asyncio
import inspect
import io
import sys
import textwrap
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field as dataclass_field
from typing import Awaitable, Callable, ParamSpec, TypeVar

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, OptionList, RichLog, Static
from textual.widgets.option_list import Option


_CallbackParameters = ParamSpec("_CallbackParameters")
_CallbackResult = TypeVar("_CallbackResult")


@contextmanager
def _capture_action_output(output: io.StringIO) -> Iterator[None]:
    previous_stdout, previous_stderr = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = output
    try:
        yield
    finally:
        # Textual can restore the process streams before it dispatches Unmount.
        if sys.stdout is output:
            sys.stdout = previous_stdout
        if sys.stderr is output:
            sys.stderr = previous_stderr


@dataclass(frozen=True)
class TUIAction:
    """Define a command, its controller callback and optional availability gate."""

    key: str
    title: str
    description: str
    run: Callable[["TerminalUI"], Awaitable[int | None] | int | None]
    enabled: Callable[[], bool] | None = None
    disabled_reason: Callable[[], str] | str = "Locked until Binance credentials validate."
    aliases: tuple[str, ...] = dataclass_field(default_factory=tuple)

    def is_enabled(self) -> bool:
        """Evaluate the command's current availability.

        Returns:
            True when the command can run or has no availability predicate.
        """
        if self.enabled is None:
            return True
        return bool(self.enabled())

    def lock_reason(self) -> str:
        """Resolve the current explanation for a disabled command.

        Returns:
            Display text supplied directly or by the reason callback.
        """
        if callable(self.disabled_reason):
            return str(self.disabled_reason())
        return str(self.disabled_reason)


@dataclass(frozen=True)
class FormField:
    """Define a prompt key, display label, initial text and input masking."""

    key: str
    label: str
    value: str = ""
    password: bool = False


def _bounded_index(highlighted: int | None, count: int) -> int:
    if count <= 0 or highlighted is None:
        return 0
    return max(0, min(int(highlighted), count - 1))


class ConfirmScreen(ModalScreen[bool]):
    """Collect the operator's affirmative or canceled confirmation."""

    BINDINGS = [
        Binding("escape", "dismiss_false", "Cancel", show=False, priority=True),
        Binding("enter", "activate_focused", "Choose", show=False, priority=True),
    ]

    def __init__(self, message: str) -> None:
        """Configure a confirmation dialog.

        Args:
            message: Text shown above Confirm and Cancel.
        """
        super().__init__()
        self.message = message

    def compose(self) -> ComposeResult:
        """Compose the confirmation dialog.

        Yields:
            The question and its Confirm and Cancel buttons.
        """
        yield Vertical(
            Label(self.message, id="confirm-label", markup=False),
            Horizontal(
                Button("Confirm", id="confirm"),
                Button("Cancel", id="cancel"),
                id="confirm-buttons",
            ),
            id="confirm-dialog",
        )

    def on_mount(self) -> None:
        """Focus Cancel when the dialog opens."""
        self.query_one("#cancel", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Dismiss the dialog using the clicked confirmation choice.

        Args:
            event: Button event identifying the selected control.
        """
        self.dismiss(event.button.id == "confirm")

    def action_activate_focused(self) -> None:
        """Confirm when the Confirm control has focus and cancel otherwise."""
        self.dismiss(getattr(self.focused, "id", "") == "confirm")

    def action_dismiss_false(self) -> None:
        """Dismiss the confirmation with a false result."""
        self.dismiss(False)


class FormScreen(ModalScreen[dict[str, str] | None]):
    """Collect submitted text values from an ordered set of fields."""

    BINDINGS = [
        Binding("escape", "dismiss_none", "Cancel", show=False, priority=True),
        Binding("enter", "activate_focused", "Choose", show=False, priority=True),
        Binding("ctrl+s", "save", "Save", show=False, priority=True),
    ]

    def __init__(self, title: str, fields: list[FormField]) -> None:
        """Configure a dialog that edits text fields.

        Args:
            title: Heading displayed above the fields.
            fields: Ordered field keys, labels, initial values and masking flags.
        """
        super().__init__()
        self.title_text = title
        self.fields = fields

    def compose(self) -> ComposeResult:
        """Compose the editable form.

        Yields:
            The heading, scrollable fields and form controls.
        """
        rows = []
        for field in self.fields:
            rows.append(
                Vertical(
                    Label(field.label, classes="form-label", markup=False),
                    Input(value=field.value, password=field.password, id=f"field-{field.key}"),
                    classes="form-row",
                )
            )
        yield Vertical(
            Label(self.title_text, id="form-title", markup=False),
            VerticalScroll(*rows, id="form-fields"),
            Horizontal(
                Button("Save", id="save"),
                Button("Cancel", id="cancel"),
                id="form-buttons",
            ),
            id="form-dialog",
        )

    def on_mount(self) -> None:
        """Focus the first input when the dialog has fields."""
        if self.fields:
            self.query_one(f"#field-{self.fields[0].key}", Input).focus()

    def _values(self) -> dict[str, str]:
        payload = {}
        for field in self.fields:
            payload[field.key] = self.query_one(f"#field-{field.key}", Input).value.strip()
        return payload

    def _submit_field_id(self, current_id: str) -> None:
        ids = [f"field-{field.key}" for field in self.fields]
        if current_id not in ids:
            self.dismiss(self._values())
            return
        index = ids.index(current_id)
        if index >= len(ids) - 1:
            self.dismiss(self._values())
            return
        self.query_one(f"#{ids[index + 1]}", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Advance to the next field or submit the final entry.

        Args:
            event: Input event identifying the submitted field.
        """
        self._submit_field_id(event.input.id or "")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Apply the form's Save or Cancel control.

        Args:
            event: Button event identifying the selected control.
        """
        if event.button.id == "save":
            self.dismiss(self._values())
        else:
            self.dismiss(None)

    def action_save(self) -> None:
        """Submit stripped values keyed by their field identifiers."""
        self.dismiss(self._values())

    def action_activate_focused(self) -> None:
        """Apply the focused button or advance from the focused input."""
        focused_id = getattr(self.focused, "id", "")
        if focused_id == "cancel":
            self.dismiss(None)
            return
        if focused_id == "save":
            self.action_save()
            return
        self._submit_field_id(focused_id)

    def action_dismiss_none(self) -> None:
        """Dismiss the form with a canceled result."""
        self.dismiss(None)


class MenuScreen(ModalScreen[str | None]):
    """Modal list-picker used for settings hubs and similar routers."""

    AUTO_FOCUS = "#menu-list"

    BINDINGS = [
        Binding("escape", "dismiss_none", "Cancel", show=False, priority=True),
        Binding("up", "cursor_up", "Up", show=False, priority=True),
        Binding("down", "cursor_down", "Down", show=False, priority=True),
        Binding("k", "cursor_up", "Up", show=False, priority=True),
        Binding("j", "cursor_down", "Down", show=False, priority=True),
        Binding("ctrl+p", "cursor_up", "Up", show=False, priority=True),
        Binding("ctrl+n", "cursor_down", "Down", show=False, priority=True),
        Binding("pageup", "page_up", "Page up", show=False, priority=True),
        Binding("pagedown", "page_down", "Page down", show=False, priority=True),
        Binding("home", "first", "First", show=False, priority=True),
        Binding("end", "last", "Last", show=False, priority=True),
        Binding("enter", "select_highlighted", "Open", show=False, priority=True),
        Binding("space", "select_highlighted", "Open", show=False, priority=True),
        *[
            Binding(str(index), f"select_index({index - 1})", f"Select {index}", show=False, priority=True)
            for index in range(1, 10)
        ],
    ]

    def __init__(
        self,
        title: str,
        options: list[tuple[str, str]],
        *,
        help_text: str = "",
    ) -> None:
        """Configure a one-choice list dialog.

        Args:
            title: Heading displayed above the list.
            options: Ordered pairs of result keys and visible labels.
            help_text: Optional instructions shown before the keyboard shortcuts.
        """
        super().__init__()
        self.title_text = title
        self.options = options
        self.help_text = help_text
        self._highlighted = 0

    def compose(self) -> ComposeResult:
        """Compose the choice menu.

        Yields:
            The heading, instructions, numbered choices and Close button.
        """
        help_text = self.help_text or "Select an item with Up/Down and press Enter."
        help_text = f"{help_text}\nKeys: Up/Down or j/k move, 1-9 select, Enter open, Escape close."
        yield Vertical(
            Label(self.title_text, id="menu-title", markup=False),
            Static(
                help_text,
                id="menu-help",
                markup=False,
            ),
            VerticalScroll(
                *[
                    Static(self._menu_row_text(index), id=f"menu-row-{index}", classes="menu-row", markup=False)
                    for index in range(len(self.options))
                ],
                id="menu-list",
            ),
            Horizontal(
                Button("Close", id="close"),
                id="menu-buttons",
            ),
            id="menu-dialog",
        )

    def on_mount(self) -> None:
        """Highlight the first option and focus the option list."""
        self._highlighted = 0
        self._sync_rows()
        self._focus_menu_list()
        self.call_later(self._focus_menu_list)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Dismiss the menu with a canceled result.

        Args:
            event: Button event from the Close control.
        """
        self.dismiss(None)

    def _menu_list(self):
        return self.query_one("#menu-list")

    def _focus_menu_list(self) -> None:
        menu_list = self._menu_list()
        self.set_focus(menu_list)
        menu_list.focus()

    def _menu_row_text(self, index: int) -> str:
        marker = ">" if index == self._highlighted else " "
        _key, label = self.options[index]
        return f"{marker} {index + 1}. {label}"

    def _sync_rows(self) -> None:
        menu_list = self._menu_list()
        setattr(menu_list, "highlighted", self._highlighted if self.options else None)
        for index in range(len(self.options)):
            row = self.query_one(f"#menu-row-{index}", Static)
            row.update(self._menu_row_text(index))
            row.set_class(index == self._highlighted, "menu-row-highlighted")
        if self.options:
            row = self.query_one(f"#menu-row-{self._highlighted}", Static)
            scroll_visible = getattr(row, "scroll_visible", None)
            if callable(scroll_visible):
                scroll_visible(animate=False)

    def _highlighted_index(self) -> int:
        return _bounded_index(self._highlighted, len(self.options))

    def _set_highlighted_index(self, index: int) -> None:
        if not self.options:
            return
        self._highlighted = max(0, min(index, len(self.options) - 1))
        self._sync_rows()
        self._focus_menu_list()

    def action_cursor_down(self) -> None:
        """Move the highlight forward by one row within the list."""
        self._set_highlighted_index(self._highlighted_index() + 1)

    def action_cursor_up(self) -> None:
        """Move the highlight backward by one row within the list."""
        self._set_highlighted_index(self._highlighted_index() - 1)

    def action_page_down(self) -> None:
        """Move the highlight forward by five rows within the list."""
        self._set_highlighted_index(self._highlighted_index() + 5)

    def action_page_up(self) -> None:
        """Move the highlight backward by five rows within the list."""
        self._set_highlighted_index(self._highlighted_index() - 5)

    def action_first(self) -> None:
        """Move the highlight to the first row when the list has options."""
        self._set_highlighted_index(0)

    def action_last(self) -> None:
        """Move the highlight to the last row when the list has options."""
        self._set_highlighted_index(len(self.options) - 1)

    def action_select_index(self, index: int) -> None:
        """Submit the result key at a valid index.

        Args:
            index: Zero-based position in the option list.
        """
        if index < 0 or index >= len(self.options):
            return
        key, _label = self.options[index]
        self.dismiss(key)

    def action_select_highlighted(self) -> None:
        """Submit the highlighted key or use the Close control when focused."""
        if getattr(self.focused, "id", "") == "close":
            self.dismiss(None)
            return
        if not self.options:
            self.dismiss(None)
            return
        self.action_select_index(self._highlighted_index())

    def action_dismiss_none(self) -> None:
        """Dismiss the menu with a canceled result."""
        self.dismiss(None)


class MultiSelectScreen(ModalScreen[list[str] | None]):
    """Return the checked values in their original option order."""

    AUTO_FOCUS = "#feature-list"

    BINDINGS = [
        Binding("escape", "dismiss_none", "Cancel", show=False, priority=True),
        Binding("up", "cursor_up", "Up", show=False, priority=True),
        Binding("down", "cursor_down", "Down", show=False, priority=True),
        Binding("k", "cursor_up", "Up", show=False, priority=True),
        Binding("j", "cursor_down", "Down", show=False, priority=True),
        Binding("ctrl+p", "cursor_up", "Up", show=False, priority=True),
        Binding("ctrl+n", "cursor_down", "Down", show=False, priority=True),
        Binding("pageup", "page_up", "Page up", show=False, priority=True),
        Binding("pagedown", "page_down", "Page down", show=False, priority=True),
        Binding("home", "first", "First", show=False, priority=True),
        Binding("end", "last", "Last", show=False, priority=True),
        Binding("space", "toggle_highlighted", "Toggle", show=False, priority=True),
        Binding("enter", "activate_focused", "Toggle", show=False, priority=True),
        Binding("ctrl+s", "save", "Save", show=False, priority=True),
        *[
            Binding(str(index), f"toggle_index({index - 1})", f"Toggle {index}", show=False, priority=True)
            for index in range(1, 10)
        ],
    ]

    def __init__(
        self,
        title: str,
        options: list[str],
        selected: list[str] | tuple[str, ...],
        *,
        help_text: str = "",
    ) -> None:
        """Configure a dialog that can submit several values.

        Args:
            title: Heading displayed above the list.
            options: Ordered selectable values.
            selected: Values checked when the dialog opens.
            help_text: Optional instructions shown before the keyboard shortcuts.
        """
        super().__init__()
        self.title_text = title
        self.options = options
        self.selected = set(selected)
        self.help_text = help_text
        self._highlighted = 0

    def compose(self) -> ComposeResult:
        """Compose the multi-select dialog.

        Yields:
            The heading, checked rows, instructions and selection controls.
        """
        help_text = self.help_text or "Use space to toggle an item. Save applies the current selection."
        help_text = f"{help_text}\nKeys: Up/Down or j/k move, 1-9 toggle, Ctrl-S save, Escape cancel."
        yield Vertical(
            Label(self.title_text, id="feature-title", markup=False),
            Static(
                help_text,
                id="feature-help",
                markup=False,
            ),
            VerticalScroll(
                *[
                    Static(
                        self._feature_row_text(index),
                        id=f"feature-row-{index}",
                        classes="feature-row",
                        markup=False,
                    )
                    for index in range(len(self.options))
                ],
                id="feature-list",
            ),
            Horizontal(
                Button("All", id="all"),
                Button("None", id="none"),
                Button("Save", id="save"),
                Button("Cancel", id="cancel"),
                id="feature-buttons",
            ),
            id="feature-dialog",
        )

    def on_mount(self) -> None:
        """Focus the first multi-select row and render its checked state."""
        self._highlighted = 0
        self._sync_rows()
        self._focus_feature_list()
        self.call_later(self._focus_feature_list)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Apply the selected bulk, save or cancel operation.

        Args:
            event: Button event from All, None, Save or Cancel.
        """
        if event.button.id == "all":
            self.selected = set(self.options)
            self._sync_rows()
            return
        if event.button.id == "none":
            self.selected.clear()
            self._sync_rows()
            return
        if event.button.id == "save":
            self.action_save()
            return
        self.dismiss(None)

    def _feature_list(self):
        return self.query_one("#feature-list")

    def _focus_feature_list(self) -> None:
        feature_list = self._feature_list()
        self.set_focus(feature_list)
        feature_list.focus()

    def _feature_row_text(self, index: int) -> str:
        marker = ">" if index == self._highlighted else " "
        option = self.options[index]
        checked = "x" if option in self.selected else " "
        return f"{marker} {index + 1}. [{checked}] {option}"

    def _selected_values(self) -> list[str]:
        return [option for option in self.options if option in self.selected]

    def _sync_rows(self) -> None:
        feature_list = self._feature_list()
        setattr(feature_list, "highlighted", self._highlighted if self.options else None)
        setattr(feature_list, "selected", self._selected_values())
        for index, option in enumerate(self.options):
            row = self.query_one(f"#feature-row-{index}", Static)
            row.update(self._feature_row_text(index))
            row.set_class(index == self._highlighted, "feature-row-highlighted")
            row.set_class(option in self.selected, "feature-row-selected")

    def _highlighted_index(self) -> int:
        return _bounded_index(self._highlighted, len(self.options))

    def _set_highlighted_index(self, index: int) -> None:
        if not self.options:
            return
        self._highlighted = max(0, min(index, len(self.options) - 1))
        self._sync_rows()
        highlighted_row = self.query_one(f"#feature-row-{self._highlighted}", Static)
        if hasattr(highlighted_row, "scroll_visible"):
            highlighted_row.scroll_visible(animate=False)
        self._focus_feature_list()

    def action_cursor_down(self) -> None:
        """Move the highlight forward by one row within the list."""
        self._set_highlighted_index(self._highlighted_index() + 1)

    def action_cursor_up(self) -> None:
        """Move the highlight backward by one row within the list."""
        self._set_highlighted_index(self._highlighted_index() - 1)

    def action_page_down(self) -> None:
        """Move the highlight forward by five rows within the list."""
        self._set_highlighted_index(self._highlighted_index() + 5)

    def action_page_up(self) -> None:
        """Move the highlight backward by five rows within the list."""
        self._set_highlighted_index(self._highlighted_index() - 5)

    def action_first(self) -> None:
        """Move the highlight to the first row when the list has options."""
        self._set_highlighted_index(0)

    def action_last(self) -> None:
        """Move the highlight to the last row when the list has options."""
        self._set_highlighted_index(len(self.options) - 1)

    def action_toggle_highlighted(self) -> None:
        """Toggle the current option when the list contains a row."""
        if not self.options:
            return
        self.action_toggle_index(self._highlighted_index())

    def action_toggle_index(self, index: int) -> None:
        """Toggle a valid option and move the highlight to it.

        Args:
            index: Zero-based position in the option list.
        """
        if index < 0 or index >= len(self.options):
            return
        self._highlighted = index
        option = self.options[index]
        if option in self.selected:
            self.selected.remove(option)
        else:
            self.selected.add(option)
        self._sync_rows()
        self._focus_feature_list()

    def action_activate_focused(self) -> None:
        """Apply the focused control or toggle the highlighted row."""
        focused_id = getattr(self.focused, "id", "")
        if focused_id == "all":
            self.selected = set(self.options)
            self._sync_rows()
            return
        if focused_id == "none":
            self.selected.clear()
            self._sync_rows()
            return
        if focused_id == "save":
            self.action_save()
            return
        if focused_id == "cancel":
            self.dismiss(None)
            return
        self.action_toggle_highlighted()

    def action_save(self) -> None:
        """Submit checked values in the original option order."""
        self.dismiss(self._selected_values())

    def action_dismiss_none(self) -> None:
        """Dismiss the multi-select dialog with a canceled result."""
        self.dismiss(None)


class TerminalUI:
    """Expose dialogs, logging and blocking callback execution to commands."""

    def __init__(self, app: "OperatorApp") -> None:
        """Bind command dialogs and activity output to a console.

        Args:
            app: Operator application that owns the screens and log.
        """
        self.app = app

    async def _await_screen(self, screen):
        loop = asyncio.get_event_loop()
        future: asyncio.Future = loop.create_future()

        def _settle(result):
            if not future.done():
                future.set_result(result)

        maybe_mount = self.app.push_screen(screen, callback=_settle)
        if inspect.isawaitable(maybe_mount):
            await maybe_mount
        return await future

    async def confirm(self, message: str) -> bool:
        """Ask the operator to confirm an action.

        Args:
            message: Text displayed above Confirm and Cancel.

        Returns:
            True when the operator confirms, and false when the dialog is canceled.
        """
        return bool(await self._await_screen(ConfirmScreen(message)))

    async def form(self, title: str, fields: list[FormField]) -> dict[str, str] | None:
        """Collect text values in a modal form.

        Args:
            title: Dialog heading.
            fields: Ordered field definitions with keys, labels and initial values.

        Returns:
            Submitted values keyed by field ID, or None when canceled.
        """
        return await self._await_screen(FormScreen(title, fields))

    async def multi_select(
        self,
        title: str,
        options: list[str],
        selected: list[str] | tuple[str, ...],
        *,
        help_text: str = "",
    ) -> list[str] | None:
        """Let the operator submit a set of selected values.

        Args:
            title: Dialog heading.
            options: Ordered values shown in the selector.
            selected: Initially selected values.
            help_text: Optional instructions displayed above the selector.

        Returns:
            Selected values in option order, or None when canceled.
        """
        return await self._await_screen(
            MultiSelectScreen(title, options, selected, help_text=help_text)
        )

    async def menu(
        self,
        title: str,
        options: list[tuple[str, str]],
        *,
        help_text: str = "",
    ) -> str | None:
        """Let the operator choose one option.

        Args:
            title: Dialog heading.
            options: Ordered value and display label pairs.
            help_text: Optional instructions displayed above the selector.

        Returns:
            The selected option value, or None when canceled.
        """
        return await self._await_screen(
            MenuScreen(title, options, help_text=help_text)
        )

    def append_log(self, text: str) -> None:
        """Send text to the operator's activity log.

        Args:
            text: Plain text displayed one line at a time.
        """
        self.app.append_log(text)

    @staticmethod
    async def run_blocking(
        func: Callable[_CallbackParameters, _CallbackResult],
        *args: _CallbackParameters.args,
        **kwargs: _CallbackParameters.kwargs,
    ) -> _CallbackResult:
        """Run a synchronous callback without blocking the UI loop.

        Args:
            func: Synchronous callable to run in a worker thread.
            *args: Positional arguments passed to the callable.
            **kwargs: Keyword arguments passed to the callable.

        Returns:
            The callback's result.
        """
        return await asyncio.to_thread(func, *args, **kwargs)


class OperatorApp(App[int]):
    """Host the terminal command list, dashboard snapshot and activity log."""

    CSS = """
    Screen {
        layout: vertical;
        background: #081018;
        color: #dbe8f2;
    }
    ConfirmScreen, FormScreen, MultiSelectScreen, MenuScreen {
        align: center middle;
    }
    #topbar {
        dock: top;
        height: 2;
    }
    #titlebar {
        height: 1;
        padding: 0 1;
        background: #102a3e;
        color: #f4fbff;
        text-style: bold;
    }
    #status {
        height: 1;
        border: none;
        background: #0b1a26;
        padding: 0 1;
        content-align: left middle;
        color: #b9d2e3;
    }
    #body {
        height: 1fr;
        padding: 1;
    }
    #nav {
        width: 30;
        min-width: 24;
        border: solid #204258;
        background: #0b141d;
    }
    .panel-title {
        height: 1;
        padding: 0 1;
        background: #102131;
        color: #7ce0c9;
        text-style: bold;
    }
    #actions {
        height: 1fr;
        border: none;
        background: #0b141d;
        color: #dbe8f2;
        padding: 0;
    }
    #actions > .option-list--option {
        color: #c2d4e2;
        padding: 0 1;
        text-wrap: nowrap;
        text-overflow: ellipsis;
        text-style: none;
    }
    #actions > .option-list--option-highlighted {
        background: #173549;
        color: #f4fbff;
        text-style: none;
    }
    #actions > .option-list--option-disabled {
        color: #617181;
        text-style: italic;
    }
    #actions:focus > .option-list--option-highlighted {
        background: #0f766e;
        color: #faffff;
        text-style: none;
    }
    #context {
        width: 1fr;
        padding-left: 1;
    }
    #action-panel {
        height: 9;
        min-height: 6;
        border: solid #204258;
        background: #0b141d;
    }
    #snapshot-panel {
        height: 1fr;
        min-height: 10;
        border: solid #204258;
        background: #0b141d;
        margin-top: 1;
    }
    #activity-panel {
        height: 12;
        min-height: 6;
        border: solid #204258;
        background: #0b141d;
        margin-top: 1;
    }
    #details {
        height: 1fr;
        border: none;
        padding: 0 1;
        color: #dbe8f2;
    }
    #preview-scroll {
        height: 1fr;
        padding: 0;
        background: #0b141d;
    }
    #preview-scroll:focus, #preview-scroll:focus-within {
        background: #0d1a26;
    }
    #preview {
        width: 1fr;
        height: auto;
        border: none;
        padding: 0 1;
        color: #dbe8f2;
    }
    #log {
        height: 1fr;
        border: none;
        padding: 0 1;
        color: #dbe8f2;
        background: #0b141d;
    }
    #log:focus {
        background: #0d1a26;
    }
    /* centralized green focus border for any panel that owns focus */
    #nav:focus-within,
    #action-panel:focus-within,
    #snapshot-panel:focus-within,
    #activity-panel:focus-within {
        border: heavy #1ad48f;
    }
    #confirm-dialog, #form-dialog, #feature-dialog, #menu-dialog {
        width: 72;
        max-width: 96%;
        height: auto;
        max-height: 92%;
        padding: 1 2;
        border: solid #2ea7a0;
        background: #0b1a26;
    }
    #feature-dialog {
        height: 80%;
    }
    #menu-dialog {
        height: auto;
    }
    #menu-list {
        height: auto;
        max-height: 16;
        border: solid #2b4b63;
        background: #05101a;
        padding: 0 1;
        margin-bottom: 1;
    }
    #menu-list:focus {
        border: solid #2ea7a0;
    }
    .menu-row {
        color: #c2d4e2;
        padding: 0 1;
        height: 1;
    }
    .menu-row-highlighted {
        background: #173549;
        color: #f4fbff;
    }
    #menu-list:focus .menu-row-highlighted {
        background: #0f766e;
        color: #faffff;
    }
    #menu-title {
        height: 2;
        padding-bottom: 1;
        text-style: bold;
        color: #f4fbff;
    }
    #menu-help {
        height: auto;
        padding-bottom: 1;
        color: #9fb4c4;
    }
    #menu-buttons {
        height: 3;
        align-horizontal: right;
        padding-top: 1;
    }
    #confirm-buttons, #form-buttons, #feature-buttons {
        height: 3;
        align-horizontal: right;
        padding-top: 1;
    }
    #form-title, #feature-title, #confirm-label {
        height: 2;
        padding-bottom: 1;
        text-style: bold;
        color: #f4fbff;
    }
    #feature-help {
        height: auto;
        padding-bottom: 1;
        color: #9fb4c4;
    }
    #form-fields {
        height: auto;
        max-height: 24;
        border: none;
        padding: 0 1 0 0;
        background: #0b1a26;
    }
    #feature-list {
        height: 1fr;
    }
    .form-row {
        height: 5;
        padding: 0;
        margin-bottom: 1;
    }
    .form-label {
        height: 1;
        padding-bottom: 0;
        color: #9fb4c4;
    }
    Input {
        border: solid #2b4b63;
        background: #05101a;
        color: #eaf2f8;
    }
    Input:focus {
        border: solid #2ea7a0;
        background: #0d2030;
        color: #ffffff;
    }
    Button {
        min-width: 10;
        padding: 0 2;
        background: #14202b;
        color: #e7f0f7;
        border: none;
        text-style: bold;
        margin: 0 1 0 0;
    }
    Button:hover {
        background: #1d3444;
        color: #ffffff;
    }
    Button:focus {
        background: #2ea7a0;
        color: #081018;
    }
    #feature-list {
        border: solid #2b4b63;
        background: #05101a;
        padding: 0 1;
    }
    #feature-list:focus {
        border: solid #2ea7a0;
    }
    .feature-row {
        color: #c2d4e2;
        background: #05101a;
        height: 1;
    }
    .feature-row-highlighted {
        color: #f4fbff;
        background: #173549;
    }
    .feature-row-selected {
        color: #7ce0c9;
        background: #05101a;
    }
    .feature-row-selected.feature-row-highlighted {
        color: #f8fffe;
        background: #0f766e;
    }
    #bottombar {
        dock: bottom;
        height: 1;
        background: #102a3e;
    }
    #connectionbar {
        width: 1fr;
        padding: 0 1;
        background: #102a3e;
        color: #7ce0c9;
        text-overflow: ellipsis;
    }
    #keybar {
        width: auto;
        padding: 0 1;
        background: #102a3e;
        color: #c2d4e2;
    }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("r", "refresh_preview", "Refresh"),
        Binding("up", "cursor_up", "Up", show=False, priority=True),
        Binding("down", "cursor_down", "Down", show=False, priority=True),
        Binding("k", "cursor_up", "Up", show=False),
        Binding("j", "cursor_down", "Down", show=False),
        Binding("ctrl+p", "cursor_up", "Up", show=False),
        Binding("ctrl+n", "cursor_down", "Down", show=False),
        Binding("pageup", "page_up", "Page up", show=False),
        Binding("pagedown", "page_down", "Page down", show=False),
        Binding("home", "first_action", "First", show=False),
        Binding("end", "last_action", "Last", show=False),
        Binding("enter", "run_selected", "Run", priority=True),
        Binding("greater_than_sign", "grow_nav", "Wider nav", show=False),
        Binding("less_than_sign", "shrink_nav", "Narrower nav", show=False),
        Binding("plus", "grow_activity", "Taller log", show=False),
        Binding("equals_sign", "grow_activity", "Taller log", show=False),
        Binding("minus", "shrink_activity", "Shorter log", show=False),
        Binding("ctrl+l", "clear_log", "Clear log", show=False),
    ]

    _NAV_WIDTH_MIN = 22
    _NAV_WIDTH_MAX = 48
    _ACTIVITY_HEIGHT_MIN = 6
    _ACTIVITY_HEIGHT_MAX = 24

    def __init__(
        self,
        *,
        title_text: str,
        actions: list[TUIAction],
        snapshot_provider: Callable[..., str],
        connection_provider: Callable[[], str] | None = None,
        connection_interval: float = 60.0,
    ) -> None:
        """Configure the actions and status providers for a console.

        Args:
            title_text: Title shown in the header.
            actions: Ordered commands available in the navigation list.
            snapshot_provider: Dashboard callback that can accept a width in terminal columns.
            connection_provider: Optional synchronous connection status callback.
            connection_interval: Seconds between connection checks, with a five-second minimum.
        """
        super().__init__()
        self.title = title_text
        self.actions_data = actions
        self.snapshot_provider = snapshot_provider
        self.connection_provider = connection_provider
        self.connection_interval = max(5.0, float(connection_interval))
        self._connection_check_lock = asyncio.Lock()
        self._connection_check_generation = 0
        self.controller = TerminalUI(self)
        self._ignored_initial_highlight = False
        self._nav_width = 30
        self._activity_height = 12
        self._last_status: str | None = None
        self._last_connection: str | None = None
        self._last_details_title: str | None = None
        self._last_details: str | None = None
        self._last_preview: str | None = None
        self._last_details_width: int = 0
        self._action_task: asyncio.Task[None] | None = None

    def compose(self) -> ComposeResult:
        """Compose the operator console.

        Yields:
            Status, command list, details, dashboard, activity and footer widgets.
        """
        with Vertical(id="topbar"):
            yield Static(self.title, id="titlebar", markup=False)
            yield Static("", id="status", markup=False)
        with Horizontal(id="body"):
            with Vertical(id="nav"):
                yield Static("Main menu", id="actions-title", classes="panel-title")
                yield OptionList(
                    *(self._make_action_option(action) for action in self.actions_data),
                    id="actions",
                )
            with Vertical(id="context"):
                with Vertical(id="action-panel"):
                    yield Static(self.actions_data[0].title if self.actions_data else "Command", id="details-title", classes="panel-title")
                    yield Static("", id="details", markup=False)
                with Vertical(id="snapshot-panel"):
                    yield Static("Dashboard snapshot", id="preview-title", classes="panel-title")
                    with VerticalScroll(id="preview-scroll", can_focus=False):
                        yield Static("", id="preview", markup=False)
                with Vertical(id="activity-panel"):
                    yield Static("Activity log", id="log-title", classes="panel-title")
                    log = RichLog(id="log", wrap=True, highlight=True, markup=False)
                    log.can_focus = False
                    yield log
        with Horizontal(id="bottombar"):
            yield Static("Connection: not checked", id="connectionbar", markup=False)
            yield Static(
                "Up/Down select  Enter run  r refresh snapshot  < > command width  - + log height  Ctrl-L clear  q quit",
                id="keybar",
                markup=False,
            )

    def on_mount(self) -> None:
        """Initialize selection and dashboard state and schedule connection checks."""
        actions = self.query_one("#actions", OptionList)
        if self.actions_data:
            actions.highlighted = self._first_enabled_action_index()
        actions.focus()
        self.refresh_action_availability()
        self.refresh_preview()
        self._update_action_details()
        if self.actions_data:
            self.set_status("Ready. Up/Down selects a command; Enter runs it.")
        else:
            self.set_status("No commands available.")
        self.set_timer(0.1, self.refresh_connection_status, name="connection-status-initial")
        self.set_interval(self.connection_interval, self.refresh_connection_status, name="connection-status")

    async def on_unmount(self) -> None:
        """Cancel and join the active asynchronous action before leaving the console."""
        task = self._action_task
        if task is not None:
            self._action_task = None
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    def on_key(self, event) -> None:
        """Keep Tab navigation on the command list when it owns the screen.

        Args:
            event: Textual keyboard event with the key and propagation controls.
        """
        if self._modal_open() or event.key not in {"tab", "shift+tab"}:
            return
        self.query_one("#actions", OptionList).focus()
        event.prevent_default()
        event.stop()

    def set_status(self, text: str) -> None:
        """Update the console status line when its text changes.

        Args:
            text: Plain text for the main status line.
        """
        if text == self._last_status:
            return
        self._last_status = text
        self.query_one("#status", Static).update(text)

    def append_log(self, text: str) -> None:
        """Append activity messages one line at a time.

        Args:
            text: Activity text to append to the log widget.
        """
        log = self.query_one("#log", RichLog)
        for line in text.splitlines() or [""]:
            log.write(line)

    def set_connection_status(self, text: str) -> None:
        """Update the connection line when its text changes.

        Args:
            text: Plain text for the connection bar.
        """
        if text == self._last_connection:
            return
        self._last_connection = text
        try:
            self.query_one("#connectionbar", Static).update(text)
        except Exception:
            return

    def _modal_open(self) -> bool:
        return len(self.screen_stack) > 1

    def _active_modal_screen(self):
        if not self._modal_open():
            return None
        try:
            screen = self.screen_stack[-1]
        except Exception:
            return None
        return None if screen is self else screen

    def _call_modal_action(self, name: str) -> bool:
        screen = self._active_modal_screen()
        if screen is None:
            return False
        action = getattr(screen, f"action_{name}", None)
        if not callable(action):
            return False
        action()
        return True

    def _update_action_details(self, *, enabled: bool | None = None) -> None:
        action = self._current_action()
        if action is None:
            return
        try:
            title = self.query_one("#details-title", Static)
        except Exception:
            title = None
        if title is not None and action.title != self._last_details_title:
            self._last_details_title = action.title
            title.update(action.title)
        details = self.query_one("#details", Static)
        width = max(24, details.size.width - 4 if details.size.width else 52)
        wrapped = textwrap.wrap(
            action.description,
            width=width,
            break_long_words=False,
            break_on_hyphens=False,
        ) or [action.description]
        if enabled is None:
            enabled = action.is_enabled()
        if enabled:
            rendered = "\n".join(wrapped)
        else:
            rendered = "\n".join([*wrapped, "", f"Locked: {action.lock_reason()}"])
        if rendered == self._last_details and width == self._last_details_width:
            return
        self._last_details = rendered
        self._last_details_width = width
        details.update(rendered)

    def refresh_preview(self) -> None:
        """Render the snapshot using the panel width in terminal columns.

        A provider that accepts only zero arguments can supply the snapshot.
        """
        preview = self.query_one("#preview", Static)
        width = max(40, preview.size.width - 2 if preview.size.width else 70)
        try:
            rendered = self.snapshot_provider(width)
        except TypeError:
            try:
                inspect.signature(self.snapshot_provider).bind(width)
            except (TypeError, ValueError):
                # An incompatible or unavailable signature uses the legacy call.
                pass
            else:
                raise
            rendered = self.snapshot_provider()
        if rendered == self._last_preview:
            return
        self._last_preview = rendered
        preview.update(rendered)

    async def refresh_connection_status(self) -> None:
        """Display the latest requested connection check and refresh command availability."""
        self._connection_check_generation += 1
        generation = self._connection_check_generation
        provider = self.connection_provider
        if provider is None:
            self.set_connection_status("Connection: no checker configured")
            return
        async with self._connection_check_lock:
            if generation != self._connection_check_generation:
                return
            try:
                line = await asyncio.to_thread(provider)
            except Exception as exc:
                line = f"Connection: check failed ({exc})"
            if generation == self._connection_check_generation:
                self.set_connection_status(line)
                self.refresh_action_availability()

    def _current_action(self) -> TUIAction | None:
        if not self.actions_data:
            return None
        option_list = self.query_one("#actions", OptionList)
        index = _bounded_index(option_list.highlighted, len(self.actions_data))
        return self.actions_data[index]

    @staticmethod
    def _action_option_label(action: TUIAction, *, enabled: bool) -> str:
        return action.title if enabled else f"{action.title}  (locked)"

    def _make_action_option(self, action: TUIAction) -> Option:
        enabled = action.is_enabled()
        return Option(
            self._action_option_label(action, enabled=enabled),
            id=action.key,
            disabled=not enabled,
        )

    def _first_enabled_action_index(self) -> int:
        for index, action in enumerate(self.actions_data):
            if action.is_enabled():
                return index
        return 0

    def _nearest_enabled_index(
        self,
        index: int,
        *,
        direction: int = 1,
        availability: Sequence[bool] | None = None,
    ) -> int:
        if not self.actions_data:
            return 0

        def is_enabled(position: int) -> bool:
            if availability is None:
                return self.actions_data[position].is_enabled()
            return availability[position]

        bounded = max(0, min(index, len(self.actions_data) - 1))
        if is_enabled(bounded):
            return bounded
        step = 1 if direction >= 0 else -1
        cursor = bounded + step
        while 0 <= cursor < len(self.actions_data):
            if is_enabled(cursor):
                return cursor
            cursor += step
        cursor = bounded - step
        while 0 <= cursor < len(self.actions_data):
            if is_enabled(cursor):
                return cursor
            cursor -= step
        return bounded

    def refresh_action_availability(self) -> None:
        """Refresh labels, disabled states and selection from one availability check per command."""
        if not self.actions_data:
            return
        try:
            option_list = self.query_one("#actions", OptionList)
        except Exception:
            return
        previous_index = _bounded_index(option_list.highlighted, len(self.actions_data))
        availability = tuple(action.is_enabled() for action in self.actions_data)
        for index, (action, enabled) in enumerate(zip(self.actions_data, availability)):
            try:
                option_list.replace_option_prompt_at_index(
                    index, self._action_option_label(action, enabled=enabled)
                )
                if enabled:
                    option_list.enable_option_at_index(index)
                else:
                    option_list.disable_option_at_index(index)
            except Exception:
                return
        safe_index = self._nearest_enabled_index(
            previous_index, availability=availability
        )
        if option_list.highlighted != safe_index:
            option_list.highlighted = safe_index
        self._update_action_details(enabled=availability[safe_index])

    def _select_action(self, index: int, *, direction: int = 1) -> TUIAction | None:
        if not self.actions_data:
            return None
        option_list = self.query_one("#actions", OptionList)
        safe_index = self._nearest_enabled_index(index, direction=direction)
        if option_list.highlighted != safe_index:
            option_list.highlighted = safe_index
        option_list.focus()
        return self.actions_data[safe_index]

    async def _execute_action(self, action: TUIAction) -> None:
        if not action.is_enabled():
            reason = action.lock_reason()
            self.append_log(reason)
            self.set_status(reason)
            return
        self.set_status(f"Running: {action.title}")
        stream = io.StringIO()
        result: int | None = None
        failure: Exception | None = None
        try:
            with _capture_action_output(stream):
                maybe_result = action.run(self.controller)
                if inspect.isawaitable(maybe_result):
                    result = await maybe_result
                else:
                    result = maybe_result
        except Exception as exc:
            failure = exc
        output = stream.getvalue().strip()
        if output:
            self.append_log(output)
        if failure is not None:
            self.append_log(f"{action.title} failed: {failure}")
            self.refresh_preview()
            self.set_status(f"{action.title} failed")
            return
        self.refresh_action_availability()
        self.refresh_preview()
        if isinstance(result, int) and result != 0:
            self.set_status(f"{action.title} failed ({result})")
        else:
            self.set_status(f"{action.title} complete ({result})")

    def _execute_action_in_background(self, action: TUIAction) -> None:
        if self._action_task is not None and not self._action_task.done():
            self.set_status("Another action is already running.")
            return

        async def runner() -> None:
            try:
                await self._execute_action(action)
            finally:
                self._action_task = None

        self._action_task = asyncio.create_task(runner())

    async def action_run_selected(self) -> None:
        """Run the selected command or activate the active dialog's focused control."""
        if self._modal_open():
            if self._call_modal_action("activate_focused"):
                return
            self._call_modal_action("select_highlighted")
            return
        action = self._current_action()
        if action is None:
            self.set_status("No commands available.")
            return
        if not action.is_enabled():
            reason = action.lock_reason()
            self.append_log(reason)
            self.set_status(reason)
            return
        if self.is_running:
            self._execute_action_in_background(action)
        else:
            await self._execute_action(action)

    def action_refresh_preview(self) -> None:
        """Refresh the dashboard and schedule a connection check from the main screen."""
        if self._modal_open():
            return
        self.refresh_preview()
        self.set_status("Dashboard snapshot refreshed")
        self.set_timer(0.1, self.refresh_connection_status, name="connection-status-manual")

    def _set_current_action_index(self, index: int) -> None:
        current = _bounded_index(self.query_one("#actions", OptionList).highlighted, len(self.actions_data))
        direction = 1 if index >= current else -1
        action = self._select_action(index, direction=direction)
        if action is None:
            return
        self._update_action_details()
        self.set_status(action.title)

    def action_cursor_down(self) -> None:
        """Move one command forward or forward the navigation action to a dialog."""
        if self._call_modal_action("cursor_down"):
            return
        if self._modal_open():
            return
        current = _bounded_index(self.query_one("#actions", OptionList).highlighted, len(self.actions_data))
        self._set_current_action_index(current + 1)

    def action_cursor_up(self) -> None:
        """Move one command backward or send the navigation action to a dialog."""
        if self._call_modal_action("cursor_up"):
            return
        if self._modal_open():
            return
        current = _bounded_index(self.query_one("#actions", OptionList).highlighted, len(self.actions_data))
        self._set_current_action_index(current - 1)

    def action_page_down(self) -> None:
        """Move five command rows forward or page through the active dialog."""
        if self._call_modal_action("page_down"):
            return
        if self._modal_open():
            return
        current = _bounded_index(self.query_one("#actions", OptionList).highlighted, len(self.actions_data))
        self._set_current_action_index(current + 5)

    def action_page_up(self) -> None:
        """Move five command rows backward or page through the active dialog."""
        if self._call_modal_action("page_up"):
            return
        if self._modal_open():
            return
        current = _bounded_index(self.query_one("#actions", OptionList).highlighted, len(self.actions_data))
        self._set_current_action_index(current - 5)

    def action_first_action(self) -> None:
        """Select the first available command or move to the active dialog's first row."""
        if self._call_modal_action("first"):
            return
        if self._modal_open():
            return
        self._set_current_action_index(self._first_enabled_action_index())

    def action_last_action(self) -> None:
        """Select the last available command or move to the active dialog's last row."""
        if self._call_modal_action("last"):
            return
        if self._modal_open():
            return
        for index in range(len(self.actions_data) - 1, -1, -1):
            if self.actions_data[index].is_enabled():
                self._set_current_action_index(index)
                return
        self._set_current_action_index(len(self.actions_data) - 1)

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        """Update details for the navigation list's current highlighted row.

        Args:
            event: Textual event containing the list and highlighted option index.
        """
        if event.option_list.id != "actions" or self._modal_open():
            return
        if not self._ignored_initial_highlight:
            self._ignored_initial_highlight = True
            if event.option_index == 0:
                return
        try:
            if event.option_list.highlighted != event.option_index:
                return
            self._update_action_details()
        except Exception:
            return

    async def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Dispatch the main-list command selected by the operator.

        Args:
            event: Textual event containing the source list and selected option index.
        """
        if event.option_list.id != "actions" or self._modal_open():
            return
        try:
            action = self._select_action(event.option_index)
        except Exception:
            return
        if action is None:
            return
        if not action.is_enabled():
            reason = action.lock_reason()
            self.append_log(reason)
            self.set_status(reason)
            return
        if self.is_running:
            self._execute_action_in_background(action)
        else:
            await self._execute_action(action)

    def _set_nav_width(self, width: int) -> None:
        bounded = max(self._NAV_WIDTH_MIN, min(self._NAV_WIDTH_MAX, width))
        if bounded == self._nav_width:
            return
        self._nav_width = bounded
        try:
            self.query_one("#nav").styles.width = bounded
        except Exception:
            return
        self.set_status(f"Command list width {bounded}")

    def _set_activity_height(self, height: int) -> None:
        bounded = max(self._ACTIVITY_HEIGHT_MIN, min(self._ACTIVITY_HEIGHT_MAX, height))
        if bounded == self._activity_height:
            return
        self._activity_height = bounded
        try:
            self.query_one("#activity-panel").styles.height = bounded
        except Exception:
            return
        self.set_status(f"Activity log height {bounded}")

    def action_grow_nav(self) -> None:
        """Increase navigation width by two columns within the console bounds."""
        if self._modal_open():
            return
        self._set_nav_width(self._nav_width + 2)

    def action_shrink_nav(self) -> None:
        """Decrease navigation width by two columns within the console bounds."""
        if self._modal_open():
            return
        self._set_nav_width(self._nav_width - 2)

    def action_grow_activity(self) -> None:
        """Increase activity log height by two rows within the console bounds."""
        if self._modal_open():
            return
        self._set_activity_height(self._activity_height + 2)

    def action_shrink_activity(self) -> None:
        """Decrease activity log height by two rows within the console bounds."""
        if self._modal_open():
            return
        self._set_activity_height(self._activity_height - 2)

    def action_clear_log(self) -> None:
        """Clear the visible activity log from the main screen."""
        if self._modal_open():
            return
        try:
            self.query_one("#log", RichLog).clear()
        except Exception:
            return
        self.set_status("Activity log cleared")


def launch_tui(
    *,
    title: str,
    actions: list[TUIAction],
    snapshot_provider: Callable[..., str],
    connection_provider: Callable[[], str] | None = None,
) -> int:
    """Run the terminal console until the operator exits.

    Args:
        title: Console title.
        actions: Ordered commands available in the console.
        snapshot_provider: Callback returning dashboard text, optionally accepting
            the preview width in terminal columns.
        connection_provider: Optional callback returning a connection status line.

    Returns:
        The console exit status, using zero when no status is provided.
    """
    app = OperatorApp(
        title_text=title,
        actions=actions,
        snapshot_provider=snapshot_provider,
        connection_provider=connection_provider,
    )
    return int(app.run() or 0)
