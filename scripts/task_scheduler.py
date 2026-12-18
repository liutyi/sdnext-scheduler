import os
import json
import threading
import time
from html import escape
from urllib.parse import quote
import gradio as gr
from PIL import Image
from uuid import uuid4
from typing import List, Optional
from collections import defaultdict
from datetime import datetime, timedelta

from modules import call_queue, shared, script_callbacks, scripts, ui_components, modeldata
from modules.shared import list_checkpoint_titles as list_checkpoint_tiles, refresh_checkpoints
from modules.cmd_args import parser
from modules.ui import create_refresh_button
from modules.ui_common import save_files
from modules.sd_models import model_path
from modules.generation_parameters_copypaste import (
    registered_param_bindings,
    register_paste_params_button,
    connect_paste_params_buttons,
    parse_generation_parameters,
    ParamBinding,
)

from agent_scheduler.task_runner import TaskRunner, get_instance
from agent_scheduler.helpers import log, compare_components_with_ids, get_components_by_ids, is_macos
from agent_scheduler.db import init as init_db, task_manager, TaskStatus
from agent_scheduler.api import regsiter_apis
from agent_scheduler.task_helpers import create_input_size, create_input_thumbnail, serialize_image

is_sdnext = parser.description == "SD.Next"
ToolButton = gr.Button if is_sdnext else ui_components.ToolButton

task_runner: TaskRunner = None

checkpoint_current = "Current Checkpoint"
checkpoint_runtime = "Runtime Checkpoint"
queue_with_every_checkpoints = "$$_queue_with_all_checkpoints_$$"
queue_skip_task = "$$_queue_skip_$$"
queue_error_prefix = "$$_queue_error_$$"

ui_placement_as_tab = "As a tab"
ui_placement_append_to_main = "Append to main UI"

placement_under_generate = "Under Generate button"
placement_between_prompt_and_generate = "Between Prompt and Generate button"

completion_action_choices = ["Do nothing", "Shut down", "Restart", "Sleep", "Hibernate", "Stop webui"]

task_filter_choices = ["All", "Bookmarked", "Done", "Failed", "Interrupted"]

enqueue_key_modifiers = [
    "Command" if is_macos else "Ctrl",
    "Control" if is_macos else "Alt",
    "Shift",
]
enqueue_default_hotkey = enqueue_key_modifiers[0] + "+KeyE"
enqueue_key_codes = {}
enqueue_key_codes.update({chr(i): "Key" + chr(i) for i in range(ord("A"), ord("Z") + 1)})
enqueue_key_codes.update({chr(i): "Digit" + chr(i) for i in range(ord("0"), ord("9") + 1)})
enqueue_key_codes.update({"`": "Backquote", "Enter": "Enter"})

task_history_retenion_map = {
    "1 day": 1,
    "3 days": 3,
    "7 days": 7,
    "14 days": 14,
    "30 days": 30,
    "90 days": 90,
    "Keep forever": 0,
}

init_db()

control_generate_button = None
control_enqueue_row = None
control_checkpoint_dropdown = None
control_submit_button = None
video_generate_button = None
video_generate_btn = None
ltx_generate_btn = None
video_enqueue_row = None
video_checkpoint_dropdown = None
video_submit_button = None


class Script(scripts.Script):
    def __init__(self):
        super().__init__()
        script_callbacks.on_app_started(lambda block, _: self.on_app_started(block))
        self.checkpoint_override = checkpoint_current
        self.generate_button = None
        self.enqueue_row = None
        self.checkpoint_dropdown = None
        self.submit_button = None

    def title(self):
        return "Agent Scheduler"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def on_checkpoint_changed(self, checkpoint):
        self.checkpoint_override = checkpoint

    def after_component(self, component, **_kwargs):
        generate_id = "txt2img_generate" if self.is_txt2img else "img2img_generate"
        generate_box = "txt2img_generate_box" if self.is_txt2img else "img2img_generate_box"
        actions_column_id = "txt2img_actions_column" if self.is_txt2img else "img2img_actions_column"
        neg_id = "txt2img_neg_prompt" if self.is_txt2img else "img2img_neg_prompt"
        toprow_id = "txt2img_toprow" if self.is_txt2img else "img2img_toprow"

        def add_enqueue_row(elem_id):
            parent = component.parent
            while parent is not None:
                if parent.elem_id == elem_id:
                    self.add_enqueue_button()
                    component.parent.children.pop()
                    parent.add(self.enqueue_row)
                    break
                parent = parent.parent

        if component.elem_id == generate_id:
            self.generate_button = component
            if getattr(shared.opts, "compact_prompt_box", False):
                add_enqueue_row(generate_box)
            else:
                if getattr(shared.opts, "queue_button_placement", placement_under_generate) == placement_under_generate:
                    add_enqueue_row(actions_column_id)
        elif component.elem_id == neg_id:
            if not getattr(shared.opts, "compact_prompt_box", False):
                if getattr(shared.opts, "queue_button_placement", placement_under_generate) == placement_between_prompt_and_generate:
                    add_enqueue_row(toprow_id)

    def on_app_started(self, block):
        if self.generate_button is not None:
            self.bind_enqueue_button(block)

    def add_enqueue_button(self):
        id_part = "img2img" if self.is_img2img else "txt2img"
        with gr.Row(elem_id=f"{id_part}_enqueue_wrapper") as row:
            self.enqueue_row = row
            hide_checkpoint = getattr(shared.opts, "queue_button_hide_checkpoint", True)
            self.checkpoint_dropdown = gr.Dropdown(
                choices=get_checkpoint_choices(),
                value=checkpoint_current,
                show_label=False,
                interactive=True,
                visible=not hide_checkpoint,
            )
            if not hide_checkpoint:
                create_refresh_button(
                    self.checkpoint_dropdown,
                    refresh_checkpoints,
                    lambda: {"choices": get_checkpoint_choices()},
                    f"refresh_{id_part}_checkpoint",
                )
            self.submit_button = gr.Button("Enqueue", elem_id=f"{id_part}_enqueue", variant="primary")

    def bind_enqueue_button(self, root: gr.Blocks):
        generate = self.generate_button
        is_img2img = self.is_img2img
        dependencies: List[dict] = [
            x for x in root.dependencies if x["trigger"] == "click" and generate._id in x["targets"]
        ]

        dependency: dict = None
        cnet_dependency: dict = None
        UiControlNetUnit = None
        for d in dependencies:
            if len(d["outputs"]) == 1:
                outputs = get_components_by_ids(root, d["outputs"])
                output = outputs[0]
                if isinstance(output, gr.State) and type(output.value).__name__ == "UiControlNetUnit":
                    cnet_dependency = d
                    UiControlNetUnit = type(output.value)

            elif len(d["outputs"]) == 4:
                dependency = d

        with root:
            if self.checkpoint_dropdown is not None:
                self.checkpoint_dropdown.change(fn=self.on_checkpoint_changed, inputs=[self.checkpoint_dropdown])

            fn_block = next(fn for fn in root.fns if compare_components_with_ids(fn.inputs, dependency["inputs"]))
            fn = self.wrap_register_ui_task()
            inputs = fn_block.inputs.copy()
            inputs.insert(0, self.checkpoint_dropdown)
            args = dict(
                fn=fn,
                _js="submit_enqueue_img2img" if is_img2img else "submit_enqueue",
                inputs=inputs,
                outputs=None,
                show_progress=False,
            )

            self.submit_button.click(**args)

            if cnet_dependency is not None:
                cnet_fn_block = next(
                    fn for fn in root.fns if compare_components_with_ids(fn.inputs, cnet_dependency["inputs"])
                )
                self.submit_button.click(
                    fn=UiControlNetUnit,
                    inputs=cnet_fn_block.inputs,
                    outputs=cnet_fn_block.outputs,
                    queue=False,
                )

    def wrap_register_ui_task(self):
        def f(request: gr.Request, *args):
            if len(args) == 0:
                raise Exception("Invalid call")

            checkpoint: str = args[0]
            task_id = args[1]
            args = args[1:]
            task_name = None

            if task_id == queue_with_every_checkpoints:
                task_id = str(uuid4())
                checkpoint = list_checkpoint_tiles()
            else:
                if not task_id.startswith("task("):
                    task_name = task_id
                    task_id = str(uuid4())

                if checkpoint is None or checkpoint == "" or checkpoint == checkpoint_current:
                    checkpoint = [shared.sd_model.sd_checkpoint_info.title]
                elif checkpoint == checkpoint_runtime:
                    checkpoint = [None]
                elif checkpoint.endswith(" checkpoints)"):
                    checkpoint_dir = " ".join(checkpoint.split(" ")[0:-2])
                    checkpoint = list(filter(lambda c: c.startswith(checkpoint_dir), list_checkpoint_tiles()))
                else:
                    checkpoint = [checkpoint]

            for i, c in enumerate(checkpoint):
                t_id = task_id if i == 0 else f"{task_id}.{i}"
                task_runner.register_ui_task(
                    t_id,
                    self.is_img2img,
                    *args,
                    checkpoint=c,
                    task_name=task_name,
                    request=request,
                )

            task_runner.execute_pending_tasks_threading()

        return f


def add_control_enqueue_button():
    global control_enqueue_row, control_checkpoint_dropdown, control_submit_button

    if control_enqueue_row is not None:
        return

    with gr.Row(elem_id="control_enqueue_wrapper") as row:
        control_enqueue_row = row
        hide_checkpoint = getattr(shared.opts, "queue_button_hide_checkpoint", True)
        control_checkpoint_dropdown = gr.Dropdown(
            choices=get_checkpoint_choices(),
            value=checkpoint_current,
            show_label=False,
            interactive=True,
            visible=not hide_checkpoint,
        )
        if not hide_checkpoint:
            create_refresh_button(
                control_checkpoint_dropdown,
                refresh_checkpoints,
                lambda: {"choices": get_checkpoint_choices()},
                "refresh_control_checkpoint",
            )
        control_submit_button = gr.Button(
            "Enqueue",
            elem_id="control_enqueue",
            elem_classes=["sd-button"],
            variant="primary",
            tooltip="Enqueue",
        )


def add_video_enqueue_button():
    global video_enqueue_row, video_checkpoint_dropdown, video_submit_button

    if video_enqueue_row is not None:
        return

    with gr.Row(elem_id="video_enqueue_wrapper") as row:
        video_enqueue_row = row
        hide_checkpoint = getattr(shared.opts, "queue_button_hide_checkpoint", True)
        video_checkpoint_dropdown = gr.Dropdown(
            choices=get_checkpoint_choices(),
            value=checkpoint_current,
            show_label=False,
            interactive=True,
            visible=not hide_checkpoint,
        )
        if not hide_checkpoint:
            create_refresh_button(
                video_checkpoint_dropdown,
                refresh_checkpoints,
                lambda: {"choices": get_checkpoint_choices()},
                "refresh_video_checkpoint",
            )
        video_submit_button = gr.Button(
            "Enqueue",
            elem_id="video_enqueue",
            elem_classes=["sd-button"],
            variant="primary",
            tooltip="Enqueue",
        )


def after_component_control(component, **_kwargs):
    global control_generate_button

    if component.elem_id != "control_generate":
        return

    control_generate_button = component
    add_control_enqueue_button()


def after_component_video(component, **_kwargs):
    global video_generate_button, video_generate_btn, ltx_generate_btn

    if component.elem_id == "video_generate_btn":
        video_generate_btn = component
        return
    if component.elem_id == "ltx_generate_btn":
        ltx_generate_btn = component
        return

    if component.elem_id != "video_generate":
        return

    video_generate_button = component
    add_video_enqueue_button()


def bind_control_enqueue_button(root: gr.Blocks):
    if control_generate_button is None or control_submit_button is None:
        log.debug("[AgentScheduler] control enqueue bind skipped (missing button)")
        return

    dependencies = [
        x
        for x in root.dependencies
        if x["trigger"] == "click" and control_generate_button._id in x["targets"]
    ]
    if len(dependencies) == 0:
        log.debug("[AgentScheduler] control enqueue bind skipped (no dependencies)")
        return

    dependency = max(dependencies, key=lambda d: len(d["inputs"]))
    fn_block = next(fn for fn in root.fns if compare_components_with_ids(fn.inputs, dependency["inputs"]))
    inputs = fn_block.inputs.copy()
    inputs.insert(0, control_checkpoint_dropdown)

    def find_input_index(elem_id: str) -> Optional[int]:
        for idx, comp in enumerate(inputs):
            if getattr(comp, "elem_id", None) == elem_id:
                return idx
        return None

    input_start_idx = find_input_index("control_input_type")
    input_ids = [getattr(comp, "elem_id", None) for comp in inputs]

    with root:
        control_submit_button.click(
            fn=wrap_register_control_task(
                input_start_idx=input_start_idx,
                ui_input_ids=input_ids,
            ),
            _js="submit_enqueue_control",
            inputs=inputs,
            outputs=None,
            show_progress=False,
        )


def bind_video_enqueue_button(root: gr.Blocks):
    if video_generate_btn is None or video_submit_button is None:
        log.debug("[AgentScheduler] video enqueue bind skipped (missing button)")
        return

    dependencies = [
        x
        for x in root.dependencies
        if x["trigger"] == "click" and video_generate_btn._id in x["targets"]
    ]
    if len(dependencies) == 0:
        log.debug("[AgentScheduler] video enqueue bind skipped (no dependencies)")
        return

    dependency = max(dependencies, key=lambda d: len(d["inputs"]))
    fn_block = next(fn for fn in root.fns if compare_components_with_ids(fn.inputs, dependency["inputs"]))
    inputs = fn_block.inputs.copy()
    inputs.insert(0, video_checkpoint_dropdown)

    input_ids = [getattr(comp, "elem_id", None) for comp in inputs]
    if "video_engine" not in input_ids:
        log.debug("[AgentScheduler] video enqueue bind skipped (video_engine missing)")
        return

    with root:
        video_submit_button.click(
            fn=wrap_register_video_task(ui_input_ids=input_ids[1:]),
            _js="submit_enqueue_video",
            inputs=inputs,
            outputs=None,
            show_progress=False,
        )


def bind_ltx_enqueue_button(root: gr.Blocks):
    if ltx_generate_btn is None or video_submit_button is None:
        log.debug("[AgentScheduler] LTX enqueue bind skipped (missing button)")
        return

    dependencies = [
        x
        for x in root.dependencies
        if x["trigger"] == "click" and ltx_generate_btn._id in x["targets"]
    ]
    if len(dependencies) == 0:
        log.debug("[AgentScheduler] LTX enqueue bind skipped (no dependencies)")
        return

    dependency = max(dependencies, key=lambda d: len(d["inputs"]))
    fn_block = next(fn for fn in root.fns if compare_components_with_ids(fn.inputs, dependency["inputs"]))
    inputs = fn_block.inputs.copy()
    inputs.insert(0, video_checkpoint_dropdown)

    input_ids = [getattr(comp, "elem_id", None) for comp in inputs]
    if "ltx_model" not in input_ids:
        log.debug("[AgentScheduler] LTX enqueue bind skipped (ltx_model missing)")
        return

    with root:
        video_submit_button.click(
            fn=wrap_register_ltx_task(ui_input_ids=input_ids[1:]),
            _js="submit_enqueue_ltx",
            inputs=inputs,
            outputs=None,
            show_progress=False,
        )

def wrap_register_control_task(
    input_start_idx: Optional[int] = None,
    ui_input_ids: Optional[List[Optional[str]]] = None,
):
    def f(request: gr.Request, *args):
        if len(args) < 2:
            raise Exception("Invalid call")

        checkpoint: str = args[0]
        task_id = args[1]

        if input_start_idx is None:
            raise ValueError("Control enqueue input alignment failed: control_input_type not found")
        start_idx = input_start_idx

        state_idx = start_idx - 2
        active_tab_idx = start_idx - 1

        state = args[state_idx] if len(args) > state_idx and state_idx >= 0 else ""
        active_tab = args[active_tab_idx] if len(args) > active_tab_idx and active_tab_idx >= 0 else "control"
        if not active_tab:
            active_tab = "control"

        control_args = list(args[start_idx:]) if len(args) > start_idx else []
        control_arg_ids = (
            ui_input_ids[start_idx:] if ui_input_ids is not None and len(ui_input_ids) > start_idx else []
        )
        named_args = {
            elem_id: value
            for elem_id, value in zip(control_arg_ids, control_args)
            if elem_id
        }
        for key in ("control_sampling", "control_sampling_alt"):
            value = named_args.get(key)
            if isinstance(value, float):
                named_args[key] = int(value)

        from modules import ui_control_helpers as control_helpers

        def serialize_control_value(value):
            if isinstance(value, list):
                return [serialize_control_value(v) for v in value]
            if isinstance(value, dict) and not value.get("cls", None):
                return {k: serialize_control_value(v) for k, v in value.items()}
            return serialize_image(value)

        input_source = serialize_control_value(control_helpers.input_source)
        input_init = serialize_control_value(control_helpers.input_init)
        input_mask = serialize_control_value(control_helpers.input_mask)
        input_thumbnail = create_input_thumbnail([input_source, input_init, input_mask])
        input_size = create_input_size([input_source, input_init, input_mask])
        input_width, input_height = input_size if input_size is not None else (None, None)
        control_mode = "image" if input_source is not None or input_init is not None or input_mask is not None else "text_only"

        task_name = None
        if task_id == queue_with_every_checkpoints:
            task_id = str(uuid4())
            checkpoint = list_checkpoint_tiles()
        else:
            if not task_id.startswith("task("):
                task_name = task_id
                task_id = str(uuid4())

            if checkpoint is None or checkpoint == "" or checkpoint == checkpoint_current:
                checkpoint = [shared.sd_model.sd_checkpoint_info.title]
            elif checkpoint == checkpoint_runtime:
                checkpoint = [None]
            elif checkpoint.endswith(" checkpoints)"):
                checkpoint_dir = " ".join(checkpoint.split(" ")[0:-2])
                checkpoint = list(filter(lambda c: c.startswith(checkpoint_dir), list_checkpoint_tiles()))
            else:
                checkpoint = [checkpoint]

        for i, c in enumerate(checkpoint):
            t_id = task_id if i == 0 else f"{task_id}.{i}"
            task_runner.register_control_task(
                t_id,
                state,
                active_tab,
                named_args,
                control_arg_ids,
                control_args,
                checkpoint=c,
                task_name=task_name,
                request=request,
                control_mode=control_mode,
                input_source=input_source,
                input_init=input_init,
                input_mask=input_mask,
                input_thumbnail=input_thumbnail,
                input_width=input_width,
                input_height=input_height,
            )

        task_runner.execute_pending_tasks_threading()

    return f


def wrap_register_video_task(ui_input_ids: Optional[List[Optional[str]]] = None):
    def f(request: gr.Request, *args):
        if len(args) < 2:
            raise Exception("Invalid call")

        checkpoint: str = args[0]
        task_id = args[1]
        if task_id == queue_skip_task:
            return
        if isinstance(task_id, str) and task_id.startswith(queue_error_prefix):
            msg = task_id[len(queue_error_prefix):]
            log.error(f"[AgentScheduler] video enqueue failed: {msg}")
            raise gr.Error(msg)
        ui_ids = ui_input_ids

        if ui_ids is None:
            raise ValueError("Video enqueue input alignment failed: missing inputs")
        if "video_engine" not in ui_ids:
            raise ValueError("Video enqueue input alignment failed: video_engine not found")

        args_values = list(args[1:])
        args_order = ui_ids
        named_args = {
            elem_id: value
            for elem_id, value in zip(args_order, args_values)
            if elem_id
        }
        engine = named_args.get("video_engine")
        model = named_args.get("video_model")
        if engine in (None, "", "None") or model in (None, "", "None"):
            msg = "Select a video model before enqueueing a video task."
            log.error(f"[AgentScheduler] video enqueue failed: {msg}")
            raise gr.Error(msg)
        log.debug(
            "[AgentScheduler] video enqueue args: ids=%s values=%s",
            args_order,
            len(args_values),
        )

        def set_arg_value(key: str, value):
            if key in args_order:
                idx = args_order.index(key)
                if len(args_values) <= idx:
                    args_values.extend([None] * (idx + 1 - len(args_values)))
                args_values[idx] = value

        init_idx = args_order.index("video_image") if "video_image" in args_order else None
        last_idx = args_order.index("video_last") if "video_last" in args_order else None

        init_image = named_args.get("video_image")
        last_image = named_args.get("video_last")
        if init_idx is not None and init_image is None and len(args_values) > init_idx:
            init_image = args_values[init_idx]
        if last_idx is not None and last_image is None and len(args_values) > last_idx:
            last_image = args_values[last_idx]

        has_init = init_image is not None
        has_last = last_image is not None
        log.debug(
            "[AgentScheduler] video enqueue images: init_idx=%s last_idx=%s has_init=%s has_last=%s init_type=%s last_type=%s",
            init_idx,
            last_idx,
            has_init,
            has_last,
            type(init_image).__name__ if init_image is not None else None,
            type(last_image).__name__ if last_image is not None else None,
        )
        named_args["has_init_image"] = has_init
        named_args["has_last_image"] = has_last

        if has_init:
            init_image = serialize_image(init_image)
            set_arg_value("video_image", init_image)
        else:
            set_arg_value("video_image", None)

        if has_last:
            last_image = serialize_image(last_image)
            set_arg_value("video_last", last_image)
        else:
            set_arg_value("video_last", None)

        named_args["input_thumbnail"] = create_input_thumbnail([init_image, last_image])

        named_args.pop("video_image", None)
        named_args.pop("video_last", None)

        if not has_init and not has_last:
            if "video_denoising_strength" not in named_args or named_args["video_denoising_strength"] is None:
                named_args["video_denoising_strength"] = 0.8
            set_arg_value("video_denoising_strength", named_args["video_denoising_strength"])

        sampler_index = named_args.get("video_sampling")
        if isinstance(sampler_index, float):
            named_args["video_sampling"] = int(sampler_index)
            set_arg_value("video_sampling", int(sampler_index))

        task_name = None
        if task_id == queue_with_every_checkpoints:
            task_id = str(uuid4())
            checkpoint = list_checkpoint_tiles()
        else:
            if not task_id.startswith("task("):
                task_name = task_id
                task_id = str(uuid4())

            if checkpoint is None or checkpoint == "" or checkpoint == checkpoint_current:
                checkpoint = [shared.sd_model.sd_checkpoint_info.title]
            elif checkpoint == checkpoint_runtime:
                checkpoint = [None]
            elif checkpoint.endswith(" checkpoints)"):
                checkpoint_dir = " ".join(checkpoint.split(" ")[0:-2])
                checkpoint = list(filter(lambda c: c.startswith(checkpoint_dir), list_checkpoint_tiles()))
            else:
                checkpoint = [checkpoint]

        for i, c in enumerate(checkpoint):
            t_id = task_id if i == 0 else f"{task_id}.{i}"
            video_mode = "text_only"
            if has_init and has_last:
                video_mode = "init_last"
            elif has_init:
                video_mode = "init_only"
            elif has_last:
                video_mode = "last_only"

            task_runner.register_video_task(
                t_id,
                named_args,
                args_order,
                args_values,
                checkpoint=c,
                task_name=task_name,
                request=request,
                video_mode=video_mode,
            )

        task_runner.execute_pending_tasks_threading()

    return f


def wrap_register_ltx_task(ui_input_ids: Optional[List[Optional[str]]] = None):
    def f(request: gr.Request, *args):
        if len(args) < 2:
            raise Exception("Invalid call")

        checkpoint: str = args[0]
        task_id = args[1]
        if task_id == queue_skip_task:
            return
        if isinstance(task_id, str) and task_id.startswith(queue_error_prefix):
            msg = task_id[len(queue_error_prefix):]
            log.error(f"[AgentScheduler] LTX enqueue failed: {msg}")
            raise gr.Error(msg)
        ui_ids = ui_input_ids

        if ui_ids is None:
            raise ValueError("LTX enqueue input alignment failed: missing inputs")
        if "ltx_model" not in ui_ids:
            raise ValueError("LTX enqueue input alignment failed: ltx_model not found")

        args_values = list(args[1:])
        args_order = ui_ids
        named_args = {
            elem_id: value
            for elem_id, value in zip(args_order, args_values)
            if elem_id
        }
        model = named_args.get("ltx_model")
        if model in (None, "", "None"):
            msg = "Select an LTX model before enqueueing a video task."
            log.error(f"[AgentScheduler] LTX enqueue failed: {msg}")
            raise gr.Error(msg)

        def set_arg_value(key: str, value):
            if key in args_order:
                idx = args_order.index(key)
                if len(args_values) <= idx:
                    args_values.extend([None] * (idx + 1 - len(args_values)))
                args_values[idx] = value

        def serialize_ltx_value(value):
            if isinstance(value, list):
                return [serialize_ltx_value(v) for v in value]
            if isinstance(value, dict) and not value.get("cls", None):
                return {k: serialize_ltx_value(v) for k, v in value.items()}
            if hasattr(value, "name"):
                return {"cls": "FilePath", "name": value.name}
            return serialize_image(value)

        for key in ("ltx_init_image", "ltx_last_image", "ltx_condition_batch"):
            value = named_args.get(key)
            value = serialize_ltx_value(value)
            named_args[key] = value
            set_arg_value(key, value)

        named_args["input_thumbnail"] = create_input_thumbnail([
            named_args.get("ltx_init_image"),
            named_args.get("ltx_last_image"),
            named_args.get("ltx_condition_batch"),
        ])

        condition_video = named_args.get("ltx_condition_video")
        if condition_video:
            log.warning(
                "[AgentScheduler] LTX condition video is queued by filepath only and is not restart-safe; "
                f'file="{condition_video}"'
            )

        sampler_index = named_args.get("ltx_sampling")
        if isinstance(sampler_index, float):
            named_args["ltx_sampling"] = int(sampler_index)
            set_arg_value("ltx_sampling", int(sampler_index))

        task_name = None
        if task_id == queue_with_every_checkpoints:
            task_id = str(uuid4())
            checkpoint = list_checkpoint_tiles()
        else:
            if not task_id.startswith("task("):
                task_name = task_id
                task_id = str(uuid4())

            if checkpoint is None or checkpoint == "" or checkpoint == checkpoint_current:
                checkpoint = [shared.sd_model.sd_checkpoint_info.title]
            elif checkpoint == checkpoint_runtime:
                checkpoint = [None]
            elif checkpoint.endswith(" checkpoints)"):
                checkpoint_dir = " ".join(checkpoint.split(" ")[0:-2])
                checkpoint = list(filter(lambda c: c.startswith(checkpoint_dir), list_checkpoint_tiles()))
            else:
                checkpoint = [checkpoint]

        for i, c in enumerate(checkpoint):
            t_id = task_id if i == 0 else f"{task_id}.{i}"
            task_runner.register_video_task(
                t_id,
                named_args,
                args_order,
                args_values,
                checkpoint=c,
                task_name=task_name,
                request=request,
                video_mode="ltx",
                task_type="video_ltx",
            )

        task_runner.execute_pending_tasks_threading()

    return f


def get_checkpoint_choices():
    checkpoints: List[str] = list_checkpoint_tiles()

    checkpoint_dirs = defaultdict(lambda: 0)
    for checkpoint in checkpoints:
        checkpoint_dir = os.path.dirname(checkpoint)
        while checkpoint_dir != "" and checkpoint_dir != "/":
            checkpoint_dirs[checkpoint_dir] += 1
            checkpoint_dir = os.path.dirname(checkpoint_dir)

    choices = checkpoints
    choices.extend([f"{d} ({checkpoint_dirs[d]} checkpoints)" for d in checkpoint_dirs.keys()])
    choices = sorted(choices)

    choices.insert(0, checkpoint_runtime)
    choices.insert(0, checkpoint_current)

    return choices


def create_send_to_buttons():
    return {
        "txt2img": ToolButton(
            "➠ text" if is_sdnext else "📝",
            elem_id="agent_scheduler_send_to_txt2img",
            tooltip="Send generation parameters to txt2img tab.",
        ),
        "img2img": ToolButton(
            "➠ image" if is_sdnext else "🖼️",
            elem_id="agent_scheduler_send_to_img2img",
            tooltip="Send image and generation parameters to img2img tab.",
        ),
        "inpaint": ToolButton(
            "➠ inpaint" if is_sdnext else "🎨️",
            elem_id="agent_scheduler_send_to_inpaint",
            tooltip="Send image and generation parameters to img2img inpaint tab.",
        ),
        "extras": ToolButton(
            "➠ process" if is_sdnext else "📐",
            elem_id="agent_scheduler_send_to_extras",
            tooltip="Send image and generation parameters to extras tab.",
        ),
    }


def infotexts_to_geninfo(infotexts: List[str]):
    all_promts = []
    all_seeds = []

    geninfo = {"infotexts": infotexts, "all_prompts": all_promts, "all_seeds": all_seeds, "index_of_first_image": 0}

    for infotext in infotexts:
        # Dynamic prompt breaks layout of infotext
        if "Template: " in infotext:
            lines = infotext.split("\n")
            lines = [l for l in lines if not (l.startswith("Template: ") or l.startswith("Negative Template: "))]
            infotext = "\n".join(lines)

        params = parse_generation_parameters(infotext)

        if "prompt" not in geninfo:
            geninfo["prompt"] = params.get("Prompt", "")
            geninfo["negative_prompt"] = params.get("Negative prompt", "")
            geninfo["seed"] = params.get("Seed", "-1")
            geninfo["sampler_name"] = params.get("Sampler", "")
            geninfo["cfg_scale"] = params.get("CFG scale", "")
            geninfo["steps"] = params.get("Steps", "0")
            geninfo["width"] = params.get("Size-1", "512")
            geninfo["height"] = params.get("Size-2", "512")

        all_promts.append(params.get("Prompt", ""))
        all_seeds.append(params.get("Seed", "-1"))

    return geninfo


def get_task_results(task_id: str, image_idx: int = None):
    task = task_manager.get_task(task_id)

    galerry = None
    video_html = None
    geninfo = None
    infotext = None
    if task is None:
        pass
    elif task.status != TaskStatus.DONE:
        infotext = f"Status: {task.status}"
        if task.status == TaskStatus.FAILED and task.result:
            infotext += f"\nError: {task.result}"
    elif task.status == TaskStatus.DONE:
        try:
            result: dict = json.loads(task.result)
            images = result.get("images", [])
            video_path = result.get("video", None)
            geninfo = result.get("geninfo", None)
            if isinstance(geninfo, dict):
                infotexts = geninfo.get("infotexts", [])
            else:
                infotexts = result.get("infotexts", [])
                geninfo = infotexts_to_geninfo(infotexts)

            if image_idx is None:
                if video_path and os.path.exists(video_path):
                    video_url = f"/agent-scheduler/v1/task/{quote(task_id, safe='')}/video"
                    video_html = (
                        '<div class="agent-scheduler-video-preview">'
                        f'<video controls preload="metadata" src="{escape(video_url)}"></video>'
                        '</div>'
                    )
                else:
                    galerry = [Image.open(i) for i in images if os.path.exists(i)]
            else:
                galerry = gr.update()
            idx = image_idx if image_idx is not None else 0
            if idx < len(infotexts):
                infotext = infotexts[idx]
            elif result.get("result_txt"):
                infotext = result.get("result_txt")
        except Exception as e:
            log.error(f"[AgentScheduler] Failed to load task result")
            log.error(e)
            infotext = f"Failed to load task result: {str(e)}"

    res = (
        gr.Textbox.update(infotext, visible=infotext is not None),
        gr.Row.update(visible=galerry is not None),
    )

    if image_idx is None:
        geninfo = json.dumps(geninfo) if geninfo else None
        res += (
            gr.update(value=galerry, visible=galerry is not None),
            gr.HTML.update(video_html, visible=video_html is not None),
            gr.Textbox.update(geninfo),
            gr.File.update(None, visible=False),
            gr.HTML.update(None),
        )

    return res


def remove_old_tasks():
    # delete task that are too old

    retention_days = 30
    if (
        getattr(shared.opts, "queue_history_retention_days", None)
        and shared.opts.queue_history_retention_days in task_history_retenion_map
    ):
        retention_days = task_history_retenion_map[shared.opts.queue_history_retention_days]

    if retention_days > 0:
        deleted_rows = task_manager.delete_tasks(before=datetime.now() - timedelta(days=retention_days))
        if deleted_rows > 0:
            log.debug(f"[AgentScheduler] Deleted {deleted_rows} tasks older than {retention_days} days")


def on_ui_tab(**_kwargs):
    grid_page_size = getattr(shared.opts, "queue_grid_page_size", 0)

    with gr.Blocks(analytics_enabled=False) as scheduler_tab:
        with gr.Tabs(elem_id="agent_scheduler_tabs"):
            with gr.Tab("Task Queue", id=0, elem_id="agent_scheduler_pending_tasks_tab"):
                with gr.Row(elem_id="agent_scheduler_pending_tasks_wrapper"):
                    with gr.Column(scale=1):
                        with gr.Row(elem_id="agent_scheduler_pending_tasks_actions", elem_classes="flex-row"):
                            paused = getattr(shared.opts, "queue_paused", False)

                            gr.Button(
                                "Pause",
                                elem_id="agent_scheduler_action_pause",
                                variant="stop",
                                visible=not paused,
                            )
                            gr.Button(
                                "Resume",
                                elem_id="agent_scheduler_action_resume",
                                variant="primary",
                                visible=paused,
                            )
                            gr.Button(
                                "Refresh",
                                elem_id="agent_scheduler_action_reload",
                                variant="secondary",
                            )
                            gr.Button(
                                "Clear",
                                elem_id="agent_scheduler_action_clear_queue",
                                variant="stop",
                            )
                            gr.Button(
                                "Export",
                                elem_id="agent_scheduler_action_export",
                                variant="secondary",
                            )
                            gr.Button(
                                "Import",
                                elem_id="agent_scheduler_action_import",
                                variant="secondary",
                            )
                            gr.HTML(f'<input type="file" id="agent_scheduler_import_file" style="display: none" accept="application/json" />')

                            with gr.Row(elem_classes=["agent_scheduler_filter_container", "flex-row", "ml-auto"]):
                                gr.Textbox(
                                    max_lines=1,
                                    placeholder="Search",
                                    label="Search",
                                    show_label=False,
                                    min_width=0,
                                    elem_id="agent_scheduler_action_search",
                                )
                        gr.HTML(
                            f'<div id="agent_scheduler_pending_tasks_grid" class="ag-theme-gradio" data-page-size="{grid_page_size}"></div>'
                        )
                    with gr.Column(scale=1):
                        gr.Gallery(
                            elem_id="agent_scheduler_current_task_images",
                            label="Output",
                            show_label=False,
                            columns=2,
                            object_fit="contain",
                        )
            with gr.Tab("Task History", id=1, elem_id="agent_scheduler_history_tab"):
                with gr.Row(elem_id="agent_scheduler_history_wrapper"):
                    with gr.Column(scale=1):
                        with gr.Row(elem_id="agent_scheduler_history_actions", elem_classes="flex-row"):
                            gr.Button(
                                "Requeue Failed",
                                elem_id="agent_scheduler_action_requeue",
                                variant="primary",
                            )
                            gr.Button(
                                "Refresh",
                                elem_id="agent_scheduler_action_refresh_history",
                                elem_classes="agent_scheduler_action_refresh",
                                variant="secondary",
                            )
                            gr.Button(
                                "Clear",
                                elem_id="agent_scheduler_action_clear_history",
                                variant="stop",
                            )

                            with gr.Row(elem_classes=["agent_scheduler_filter_container", "flex-row", "ml-auto"]):
                                status = gr.Dropdown(
                                    elem_id="agent_scheduler_status_filter",
                                    choices=task_filter_choices,
                                    value="All",
                                    show_label=False,
                                    min_width=0,
                                )
                                gr.Textbox(
                                    max_lines=1,
                                    placeholder="Search",
                                    label="Search",
                                    show_label=False,
                                    min_width=0,
                                    elem_id="agent_scheduler_action_search_history",
                                )
                        gr.HTML(
                            f'<div id="agent_scheduler_history_tasks_grid" class="ag-theme-gradio" data-page-size="{grid_page_size}"></div>'
                        )
                    with gr.Column(scale=1, elem_id="agent_scheduler_history_results"):
                        galerry = gr.Gallery(
                            elem_id="agent_scheduler_history_gallery",
                            label="Output",
                            show_label=False,
                            columns=2,
                            preview=True,
                            object_fit="contain",
                        )
                        video = gr.HTML(
                            elem_id="agent_scheduler_history_video",
                            visible=False,
                        )
                        with gr.Row(
                            elem_id="agent_scheduler_history_result_actions",
                            visible=False,
                        ) as result_actions:
                            if is_sdnext:
                                with gr.Group():
                                    save = ToolButton(
                                        "💾",
                                        elem_id="agent_scheduler_save",
                                        tooltip=f"Save the image to a dedicated directory ({shared.opts.outdir_save}).",
                                    )
                                    save_zip = None
                            else:
                                save = ToolButton(
                                    "💾",
                                    elem_id="agent_scheduler_save",
                                    tooltip=f"Save the image to a dedicated directory ({shared.opts.outdir_save}).",
                                )
                                save_zip = ToolButton(
                                    "🗃️",
                                    elem_id="agent_scheduler_save_zip",
                                    tooltip=f"Save zip archive with images to a dedicated directory ({shared.opts.outdir_save})",
                                )
                            send_to_buttons = create_send_to_buttons()
                        with gr.Group():
                            generation_info = gr.Textbox(visible=False, elem_id=f"agent_scheduler_generation_info")
                            infotext = gr.TextArea(
                                label="Generation Info",
                                elem_id=f"agent_scheduler_history_infotext",
                                interactive=False,
                                visible=True,
                                lines=3,
                            )
                            download_files = gr.File(
                                None,
                                file_count="multiple",
                                interactive=False,
                                show_label=False,
                                visible=False,
                                elem_id=f"agent_scheduler_download_files",
                            )
                            html_log = gr.HTML(elem_id=f"agent_scheduler_html_log", elem_classes="html-log")
                            selected_task = gr.Textbox(
                                elem_id="agent_scheduler_history_selected_task",
                                visible=False,
                                show_label=False,
                            )
                            selected_image_id = gr.Textbox(
                                elem_id="agent_scheduler_history_selected_image",
                                visible=False,
                                show_label=False,
                            )

        # register event handlers
        status.change(
            fn=lambda x: None,
            _js="agent_scheduler_status_filter_changed",
            inputs=[status],
        )
        save.click(
            fn=lambda x, y, z: call_queue.wrap_gradio_call(save_files)(x, y, False, int(z)),
            _js="(x, y, z) => [x, y, selected_gallery_index()]",
            inputs=[generation_info, galerry, infotext],
            outputs=[download_files, html_log],
            show_progress=False,
        )
        if save_zip:
            save_zip.click(
                fn=lambda x, y, z: call_queue.wrap_gradio_call(save_files)(x, y, True, int(z)),
                _js="(x, y, z) => [x, y, selected_gallery_index()]",
                inputs=[generation_info, galerry, infotext],
                outputs=[download_files, html_log],
            )
        selected_task.change(
            fn=lambda x: get_task_results(x, None),
            inputs=[selected_task],
            outputs=[infotext, result_actions, galerry, video, generation_info, download_files, html_log],
        )
        selected_image_id.change(
            fn=lambda x, y: get_task_results(x, image_idx=int(y)),
            inputs=[selected_task, selected_image_id],
            outputs=[infotext, result_actions],
        )
        try:
            for paste_tabname, paste_button in send_to_buttons.items():
                register_paste_params_button(
                    ParamBinding(
                        paste_button=paste_button,
                        tabname=paste_tabname,
                        source_text_component=infotext,
                        source_image_component=galerry,
                    )
                )
        except:
            pass

    return [(scheduler_tab, "Agent Scheduler", "agent_scheduler")]


def on_ui_settings():
    section = ("agent_scheduler", "Agent Scheduler")
    shared.opts.add_option(
        "queue_paused",
        shared.OptionInfo(
            False,
            "Disable queue auto-processing",
            gr.Checkbox,
            {"interactive": True},
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_button_hide_checkpoint",
        shared.OptionInfo(
            True,
            "Hide the custom checkpoint dropdown",
            gr.Checkbox,
            {},
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_button_placement",
        shared.OptionInfo(
            placement_under_generate,
            "Queue button placement",
            gr.Radio,
            lambda: {
                "choices": [
                    placement_under_generate,
                    placement_between_prompt_and_generate,
                ]
            },
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_ui_placement",
        shared.OptionInfo(
            ui_placement_as_tab,
            "Task queue UI placement",
            gr.Radio,
            lambda: {
                "choices": [
                    ui_placement_as_tab,
                    ui_placement_append_to_main,
                ]
            },
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_history_retention_days",
        shared.OptionInfo(
            "30 days",
            "Auto delete queue history (bookmarked tasks excluded)",
            gr.Radio,
            lambda: {
                "choices": list(task_history_retenion_map.keys()),
            },
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_automatic_requeue_failed_task",
        shared.OptionInfo(
            False,
            "Auto requeue failed tasks",
            gr.Checkbox,
            {},
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_grid_page_size",
        shared.OptionInfo(
            0,
            "Task list page size (0 for auto)",
            gr.Slider,
            {"minimum": 0, "maximum": 200, "step": 1},
            section=section,
        ),
    )

    def enqueue_keyboard_shortcut(disabled: bool, modifiers, key_code: str):
        if disabled:
            modifiers.insert(0, "Disabled")

        shortcut = "+".join(sorted(modifiers) + [enqueue_key_codes[key_code]])

        return (
            shortcut,
            gr.CheckboxGroup.update(interactive=not disabled),
            gr.Dropdown.update(interactive=not disabled),
        )

    def enqueue_keyboard_shortcut_ui(**_kwargs):
        value = _kwargs.get("value", enqueue_default_hotkey)
        parts = value.split("+")
        key = parts.pop()
        key_code_value = [k for k, v in enqueue_key_codes.items() if v == key]
        modifiers = [m for m in parts if m in enqueue_key_modifiers]
        disabled = "Disabled" in value

        with gr.Group(elem_id="enqueue_keyboard_shortcut_wrapper"):
            modifiers = gr.CheckboxGroup(
                enqueue_key_modifiers,
                value=modifiers,
                label="Enqueue keyboard shortcut",
                elem_id="enqueue_keyboard_shortcut_modifiers",
                interactive=not disabled,
            )
            key_code = gr.Dropdown(
                choices=list(enqueue_key_codes.keys()),
                value="E" if len(key_code_value) == 0 else key_code_value[0],
                elem_id="enqueue_keyboard_shortcut_key",
                label="Key",
                interactive=not disabled,
            )
            shortcut = gr.Textbox(**_kwargs)
            disable = gr.Checkbox(
                value=disabled,
                elem_id="enqueue_keyboard_shortcut_disable",
                label="Disable keyboard shortcut",
            )

        modifiers.change(
            fn=enqueue_keyboard_shortcut,
            inputs=[disable, modifiers, key_code],
            outputs=[shortcut, modifiers, key_code],
        )
        key_code.change(
            fn=enqueue_keyboard_shortcut,
            inputs=[disable, modifiers, key_code],
            outputs=[shortcut, modifiers, key_code],
        )
        disable.change(
            fn=enqueue_keyboard_shortcut,
            inputs=[disable, modifiers, key_code],
            outputs=[shortcut, modifiers, key_code],
        )

        return shortcut

    shared.opts.add_option(
        "queue_keyboard_shortcut",
        shared.OptionInfo(
            enqueue_default_hotkey,
            "Enqueue keyboard shortcut",
            enqueue_keyboard_shortcut_ui,
            {
                "interactive": False,
            },
            section=section,
        ),
    )
    shared.opts.add_option(
        "queue_completion_action",
        shared.OptionInfo(
            "Do nothing",
            "Action after queue completion",
            gr.Radio,
            lambda: {
                "choices": completion_action_choices,
            },
            section=section,
        ),
    )


def schedule_startup_queue(task_runner: TaskRunner):
    start = time.monotonic()
    delay = 0.5
    timeout = 120

    def try_start():
        if task_runner is None or task_runner.dispose:
            return
        if modeldata.model_data.locked or shared.state.job == "Load model":
            if time.monotonic() - start > timeout:
                log.warning("[AgentScheduler] Startup wait timed out; starting queue runner")
                task_runner.execute_pending_tasks_threading()
                return
            threading.Timer(delay, try_start).start()
            return
        task_runner.execute_pending_tasks_threading()

    threading.Timer(delay, try_start).start()


def on_app_started(block: gr.Blocks, app):
    global task_runner
    task_runner = get_instance(block)
    regsiter_apis(app, task_runner)
    task_runner.on_task_cleared(lambda: remove_old_tasks())

    def finish_startup_bindings():
        bind_control_enqueue_button(block)
        bind_video_enqueue_button(block)
        bind_ltx_enqueue_button(block)
        schedule_startup_queue(task_runner)

    threading.Timer(0.1, finish_startup_bindings).start()

    if getattr(shared.opts, "queue_ui_placement", "") == ui_placement_append_to_main and block:
        with block:
            with block.children[1]:
                bindings = registered_param_bindings.copy()
                registered_param_bindings.clear()
                on_ui_tab()
                connect_paste_params_buttons()
                registered_param_bindings.extend(bindings)


if getattr(shared.opts, "queue_ui_placement", "") != ui_placement_append_to_main:
    script_callbacks.on_ui_tabs(on_ui_tab)

script_callbacks.on_ui_settings(on_ui_settings)
script_callbacks.on_app_started(on_app_started)
script_callbacks.on_after_component(after_component_control)
script_callbacks.on_after_component(after_component_video)
