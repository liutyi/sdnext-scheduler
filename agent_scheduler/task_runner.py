import os
import ctypes
import json
import subprocess
import time
import traceback
import threading
import gradio as gr

from datetime import datetime, timezone
from types import SimpleNamespace
from pydantic import BaseModel
from typing import Any, Callable, Union, Optional, List, Dict
from fastapi import FastAPI
from PIL import Image

from modules import progress, shared, script_callbacks, call_queue
from modules.call_queue import queue_lock, wrap_gradio_call
from modules.txt2img import txt2img
from modules.img2img import img2img
from modules.api.api import Api
from modules.api.models import (
    StableDiffusionTxt2ImgProcessingAPI,
    StableDiffusionImg2ImgProcessingAPI,
)

from .db import TaskStatus, Task, task_manager
from .helpers import (
    log,
    detect_control_net,
    get_component_by_elem_id,
    get_dict_attribute,
    is_windows,
    is_macos,
    get_current_task_id,
    _exit,
)
from .task_helpers import (
    encode_image_to_base64,
    serialize_img2img_image_args,
    deserialize_img2img_image_args,
    deserialize_image,
    serialize_script_args,
    deserialize_script_args,
    serialize_api_task_args,
    map_ui_task_args_list_to_named_args,
    map_named_args_to_ui_task_args_list,
    create_input_thumbnail,
    create_input_size,
)


class OutOfMemoryError(Exception):
    def __init__(self, message="CUDA out of memory") -> None:
        self.message = message
        super().__init__(message)


class FakeRequest:
    def __init__(self, username: str = None):
        self.username = username


class ParsedTaskArgs(BaseModel):
    is_ui: bool
    named_args: Dict[str, Any]
    script_args: List[Any]
    checkpoint: Optional[str] = None
    vae: Optional[str] = None


class ControlTaskArgs(BaseModel):
    state: str
    active_tab: Optional[str]
    named_args: Dict[str, Any]
    args_order: List[Optional[str]]
    args_values: List[Any]
    control_mode: str
    input_source: Any = None
    input_init: Any = None
    input_mask: Any = None
    input_thumbnail: Optional[str] = None
    input_width: Optional[int] = None
    input_height: Optional[int] = None
    checkpoint: Optional[str] = None


class VideoTaskArgs(BaseModel):
    named_args: Dict[str, Any]
    args_order: List[Optional[str]]
    args_values: List[Any]
    video_mode: str
    checkpoint: Optional[str] = None


class TaskRunner:
    instance = None

    def __init__(self, UiControlNetUnit=None):
        self.UiControlNetUnit = UiControlNetUnit

        self.__total_pending_tasks: int = 0
        self.__current_thread: threading.Thread = None
        self.__api = Api(FastAPI(), queue_lock)

        self.__saved_images_path: List[str] = []
        script_callbacks.on_image_saved(self.__on_image_saved)
        self.__last_task_type = None

        self.script_callbacks = {
            "task_registered": [],
            "task_started": [],
            "task_finished": [],
            "task_cleared": [],
        }

        # Mark this to True when reload UI
        self.dispose = False
        self.interrupted = None

        if TaskRunner.instance is not None:
            raise Exception("TaskRunner instance already exists")
        TaskRunner.instance = self

    @property
    def current_task_id(self) -> Union[str, None]:
        return get_current_task_id()

    @property
    def is_executing_task(self) -> bool:
        return self.__current_thread and self.__current_thread.is_alive()

    @property
    def paused(self) -> bool:
        return getattr(shared.opts, "queue_paused", False)

    def __pending_task_count(self) -> int:
        return task_manager.count_tasks(status="pending")

    def __log_task_queued(self, task: Task):
        if self.paused:
            queue_state = "paused"
        elif self.is_executing_task:
            queue_state = "executing"
        else:
            queue_state = "ready"
        log.info(
            f"[AgentScheduler] Queued {task.type} task {task.id}; "
            f"queue is {queue_state}; pending tasks: {self.__pending_task_count()}"
        )

    def __serialize_ui_task_args(
        self,
        is_img2img: bool,
        *args,
        checkpoint: str = None,
        vae: str = None,
        request: gr.Request = None,
    ):
        named_args, script_args = map_ui_task_args_list_to_named_args(list(args), is_img2img)

        # loop through named_args and serialize images
        if is_img2img:
            serialize_img2img_image_args(named_args)
            named_args["input_thumbnail"] = create_input_thumbnail(named_args)
            input_size = create_input_size(named_args)
            if input_size is not None:
                named_args["input_width"], named_args["input_height"] = input_size

        if "request" in named_args:
            named_args["request"] = {"username": request.username}

        params = json.dumps(
            {
                "args": named_args,
                "checkpoint": checkpoint,
                "vae": vae,
                "is_ui": True,
                "is_img2img": is_img2img,
            }
        )
        script_params = serialize_script_args(script_args)

        return (params, script_params)

    def __serialize_api_task_args(
        self,
        is_img2img: bool,
        checkpoint: str = None,
        vae: str = None,
        **api_args,
    ):
        named_args = serialize_api_task_args(api_args, is_img2img, checkpoint=checkpoint, vae=vae)
        checkpoint = get_dict_attribute(named_args, "override_settings.sd_model_checkpoint", None)
        script_args = named_args.pop("script_args", [])
        if is_img2img:
            named_args["input_thumbnail"] = create_input_thumbnail(named_args.get("init_images", []))
            input_size = create_input_size(named_args.get("init_images", []))
            if input_size is not None:
                named_args["input_width"], named_args["input_height"] = input_size

        params = json.dumps(
            {
                "args": named_args,
                "checkpoint": checkpoint,
                "is_ui": False,
                "is_img2img": is_img2img,
            }
        )
        script_params = serialize_script_args(script_args)
        return (params, script_params)

    def __deserialize_ui_task_args(
        self,
        is_img2img: bool,
        named_args: Dict,
        script_args: List,
        checkpoint: str = None,
        vae: str = None,
    ):
        """
        Deserialize UI task arguments
        In-place update named_args and script_args
        """

        # Apply checkpoint override
        if checkpoint is not None:
            override: List[str] = named_args.get("override_settings_texts", [])
            override = [x for x in override if not x.startswith("Model hash: ")]
            if checkpoint != "System":
                override.append("Model hash: " + checkpoint)
            named_args["override_settings_texts"] = override

        # Apply VAE override
        if vae is not None:
            override: List[str] = named_args.get("override_settings_texts", [])
            override = [x for x in override if not x.startswith("VAE: ")]
            override.append("VAE: " + vae)
            named_args["override_settings_texts"] = override

        # A1111 1.5.0-RC has new request field
        if "request" in named_args:
            named_args["request"] = FakeRequest(**named_args["request"])

        # loop through image_args and deserialize images
        if is_img2img:
            deserialize_img2img_image_args(named_args)

        # loop through script_args and deserialize images
        script_args = deserialize_script_args(script_args, self.UiControlNetUnit)

        return (named_args, script_args)

    def __deserialize_api_task_args(
        self,
        is_img2img: bool,
        named_args: Dict,
        script_args: List,
        checkpoint: str = None,
        vae: str = None,
    ):
        # Apply checkpoint override
        if checkpoint is not None:
            override: Dict = named_args.get("override_settings", {})
            if checkpoint != "System":
                override["sd_model_checkpoint"] = checkpoint
            else:
                override.pop("sd_model_checkpoint", None)
            named_args["override_settings"] = override

        # Apply VAE override
        if vae is not None:
            override: Dict = named_args.get("override_settings", {})
            override["sd_vae"] = vae
            named_args["override_settings"] = override

        # load images from disk
        if is_img2img:
            init_images = named_args.get("init_images")
            for i, img in enumerate(init_images):
                if isinstance(img, str) and os.path.isfile(img):
                    image = Image.open(img)
                    init_images[i] = encode_image_to_base64(image)

        # force image saving
        named_args.update({"save_images": True, "send_images": False})

        script_args = deserialize_script_args(script_args)
        return (named_args, script_args)

    def parse_task_args(self, task: Task, deserialization: bool = True):
        parsed: Dict[str, Any] = json.loads(task.params)

        is_ui = parsed.get("is_ui", True)
        is_img2img = parsed.get("is_img2img", None)
        checkpoint = parsed.get("checkpoint", None)
        vae = parsed.get("vae", None)
        named_args: Dict[str, Any] = parsed["args"]
        script_args: List[Any] = parsed.get("script_args", task.script_params)

        if is_ui and deserialization:
            named_args, script_args = self.__deserialize_ui_task_args(
                is_img2img, named_args, script_args, checkpoint=checkpoint, vae=vae
            )
        elif deserialization:
            named_args, script_args = self.__deserialize_api_task_args(
                is_img2img, named_args, script_args, checkpoint=checkpoint, vae=vae
            )
        else:
            # ignore script_args if not deserialization
            script_args = []

        return ParsedTaskArgs(
            is_ui=is_ui,
            named_args=named_args,
            script_args=script_args,
            checkpoint=checkpoint,
            vae=vae,
        )

    def parse_control_task_args(self, task: Task):
        parsed: Dict[str, Any] = json.loads(task.params)
        named_args = parsed.get("args", None)
        args_order = parsed.get("args_order", None)
        args_values = parsed.get("args_values", None)
        if named_args is None or args_order is None or args_values is None:
            raise ValueError("Control task args missing; re-enqueue the task.")
        return ControlTaskArgs(
            state=parsed.get("state", ""),
            active_tab=parsed.get("active_tab", "control") or "control",
            named_args=named_args,
            args_order=args_order,
            args_values=args_values,
            control_mode=parsed.get("control_mode", "text_only"),
            input_source=parsed.get("input_source", None),
            input_init=parsed.get("input_init", None),
            input_mask=parsed.get("input_mask", None),
            input_thumbnail=parsed.get("input_thumbnail", None),
            input_width=parsed.get("input_width", None),
            input_height=parsed.get("input_height", None),
            checkpoint=parsed.get("checkpoint", None),
        )

    def parse_video_task_args(self, task: Task):
        parsed: Dict[str, Any] = json.loads(task.params)
        named_args = parsed.get("args", None)
        args_order = parsed.get("args_order", None)
        args_values = parsed.get("args_values", None)
        if named_args is None or args_order is None or args_values is None:
            raise ValueError("Video task args missing; re-enqueue the task.")
        return VideoTaskArgs(
            named_args=named_args,
            args_order=args_order,
            args_values=args_values,
            video_mode=parsed.get("video_mode", "text_only"),
            checkpoint=parsed.get("checkpoint", None),
        )

    def register_ui_task(
        self,
        task_id: str,
        is_img2img: bool,
        *args,
        checkpoint: str = None,
        task_name: str = None,
        request: gr.Request = None,
    ):
        progress.add_task_to_queue(task_id)

        vae = getattr(shared.opts, "sd_vae", "Automatic")

        (params, script_args) = self.__serialize_ui_task_args(
            is_img2img, *args, checkpoint=checkpoint, vae=vae, request=request
        )

        task_type = "img2img" if is_img2img else "txt2img"
        task = Task(
            id=task_id,
            name=task_name,
            type=task_type,
            params=params,
            script_params=script_args,
        )
        task_manager.add_task(task)

        self.__run_callbacks("task_registered", task_id, is_img2img=is_img2img, is_ui=True, args=params)
        self.__total_pending_tasks += 1
        self.__log_task_queued(task)

        return task

    def register_api_task(
        self,
        task_id: str,
        api_task_id: str,
        is_img2img: bool,
        args: Dict,
        checkpoint: str = None,
        vae: str = None,
    ):
        progress.add_task_to_queue(task_id)

        (params, script_params) = self.__serialize_api_task_args(is_img2img, checkpoint=checkpoint, vae=vae, **args)

        task_type = "img2img" if is_img2img else "txt2img"
        task = Task(
            id=task_id,
            api_task_id=api_task_id,
            type=task_type,
            params=params,
            script_params=script_params,
        )
        task_manager.add_task(task)

        self.__run_callbacks("task_registered", task_id, is_img2img=is_img2img, is_ui=False, args=params)
        self.__total_pending_tasks += 1
        self.__log_task_queued(task)

        return task

    def register_control_task(
        self,
        task_id: str,
        state: str,
        active_tab: str,
        named_args: Dict[str, Any],
        args_order: List[Optional[str]],
        args_values: List[Any],
        checkpoint: str = None,
        task_name: str = None,
        request: gr.Request = None,
        control_mode: str = "text_only",
        input_source: Any = None,
        input_init: Any = None,
        input_mask: Any = None,
        input_thumbnail: str = None,
        input_width: int = None,
        input_height: int = None,
    ):
        progress.add_task_to_queue(task_id)

        params = json.dumps(
            {
                "state": state,
                "active_tab": active_tab,
                "args": named_args,
                "args_order": args_order,
                "args_values": args_values,
                "control_mode": control_mode,
                "input_source": input_source,
                "input_init": input_init,
                "input_mask": input_mask,
                "input_thumbnail": input_thumbnail,
                "input_width": input_width,
                "input_height": input_height,
                "checkpoint": checkpoint,
                "is_ui": True,
            }
        )

        task = Task(
            id=task_id,
            name=task_name,
            type="control",
            params=params,
            script_params=b"",
        )
        task_manager.add_task(task)

        self.__run_callbacks("task_registered", task_id, is_img2img=False, is_ui=True, args=params)
        self.__total_pending_tasks += 1
        self.__log_task_queued(task)

        return task

    def register_video_task(
        self,
        task_id: str,
        named_args: Dict[str, Any],
        args_order: List[Optional[str]],
        args_values: List[Any],
        checkpoint: str = None,
        task_name: str = None,
        request: gr.Request = None,
        video_mode: str = "text_only",
        task_type: str = "video_text",
    ):
        progress.add_task_to_queue(task_id)

        params = json.dumps(
            {
                "args": named_args,
                "args_order": args_order,
                "args_values": args_values,
                "video_mode": video_mode,
                "checkpoint": checkpoint,
                "is_ui": True,
            }
        )

        task = Task(
            id=task_id,
            name=task_name,
            type=task_type,
            params=params,
            script_params=b"",
        )
        task_manager.add_task(task)

        self.__run_callbacks("task_registered", task_id, is_img2img=False, is_ui=True, args=params)
        self.__total_pending_tasks += 1
        self.__log_task_queued(task)

        return task

    def execute_task(self, task: Task, get_next_task: Callable[[], Task]):
        while True:
            if self.dispose:
                break

            if get_current_task_id() is None:
                task_id = task.id
                is_img2img = task.type == "img2img"
                log.info(f"[AgentScheduler] Executing task {task_id}")

                if task.type == "control":
                    task_args = self.parse_control_task_args(task)
                    task_meta = {
                        "is_img2img": False,
                        "is_ui": True,
                        "task": task,
                    }
                elif task.type in ("video_text", "video_ltx"):
                    task_args = self.parse_video_task_args(task)
                    task_meta = {
                        "is_img2img": False,
                        "is_ui": True,
                        "task": task,
                    }
                else:
                    task_args = self.parse_task_args(task)
                    task_meta = {
                        "is_img2img": is_img2img,
                        "is_ui": task_args.is_ui,
                        "task": task,
                    }

                self.interrupted = None
                self.__saved_images_path = []
                self.__run_callbacks("task_started", task_id, **task_meta)

                # enable image saving
                samples_save = shared.opts.samples_save
                shared.opts.samples_save = True

                if task.type not in ("video_text", "video_ltx"):
                    self.__wait_for_model_ready()
                self.__prepare_task_model(task.type)
                res = self.__execute_task(task_id, is_img2img, task_args, task_type=task.type)
                self.__last_task_type = task.type

                # disable image saving
                shared.opts.samples_save = samples_save

                if not res or isinstance(res, Exception):
                    if isinstance(res, OutOfMemoryError):
                        log.error(f"[AgentScheduler] Task {task_id} failed: CUDA OOM. Queue will be paused.")
                        shared.opts.queue_paused = True
                    else:
                        log.error(f"[AgentScheduler] Task {task_id} failed: {res}")
                        log.debug(traceback.format_exc())

                    if getattr(shared.opts, "queue_automatic_requeue_failed_task", False):
                        log.info(f"[AgentScheduler] Requeue task {task_id}")
                        self.__update_task_state(
                            task,
                            TaskStatus.PENDING,
                            priority=int(datetime.now(timezone.utc).timestamp() * 1000),
                        )
                    else:
                        self.__update_task_state(
                            task,
                            TaskStatus.FAILED,
                            result=str(res) if res else None,
                        )
                        log.info(f"[AgentScheduler] Task {task_id} finished: status=failed")
                        self.__run_callbacks("task_finished", task_id, status=TaskStatus.FAILED, **task_meta)
                else:
                    is_interrupted = self.interrupted == task_id
                    if is_interrupted:
                        log.info(f"\n[AgentScheduler] Task {task.id} interrupted")
                        self.__update_task_state(task, TaskStatus.INTERRUPTED)
                        log.info(f"[AgentScheduler] Task {task_id} finished: status=interrupted")
                        self.__run_callbacks(
                            "task_finished",
                            task_id,
                            status=TaskStatus.INTERRUPTED,
                            **task_meta,
                        )
                    else:
                        if task.type == "control":
                            result = {
                                "images": self.__saved_images_path.copy(),
                                "geninfo": None,
                                "result_txt": res.get("result_txt") if isinstance(res, dict) else None,
                            }
                        elif task.type in ("video_text", "video_ltx"):
                            result = {
                                "images": self.__saved_images_path.copy(),
                                "geninfo": res.get("geninfo") if isinstance(res, dict) else None,
                                "video": res.get("video") if isinstance(res, dict) else None,
                            }
                        else:
                            geninfo = json.loads(res)
                            result = {
                                "images": self.__saved_images_path.copy(),
                                "geninfo": geninfo,
                            }

                        self.__update_task_state(
                            task,
                            TaskStatus.DONE,
                            result=json.dumps(result),
                        )
                        log.info(f"[AgentScheduler] Task {task_id} finished: status=done")
                        self.__run_callbacks(
                            "task_finished",
                            task_id,
                            status=TaskStatus.DONE,
                            result=result,
                            **task_meta,
                        )

                self.__saved_images_path = []
            else:
                time.sleep(2)
                continue

            task = get_next_task()
            if not task:
                if not self.paused:
                    time.sleep(1)
                    self.__on_completed()
                break

    def __update_task_state(
        self,
        task: Task,
        status: TaskStatus,
        result: Optional[str] = None,
        priority: Optional[int] = None,
    ):
        current = task_manager.get_task(task.id)
        if current is not None:
            task.params = current.params
            task.name = current.name
            task.api_task_callback = current.api_task_callback
            task.api_task_id = current.api_task_id
            task.bookmarked = current.bookmarked
            if priority is None:
                task.priority = current.priority
        task.status = status
        if result is not None:
            task.result = result
        if priority is not None:
            task.priority = priority
        task_manager.update_task(task)

    def execute_pending_tasks_threading(self):
        if self.paused:
            log.info(f"[AgentScheduler] Queue is paused; pending tasks: {self.__pending_task_count()}")
            return

        if self.is_executing_task:
            log.info(f"[AgentScheduler] Queue runner already active; pending tasks: {self.__pending_task_count()}")
            return

        pending_task = self.__get_pending_task()
        if pending_task:
            log.info(f"[AgentScheduler] Starting queue runner; pending tasks: {self.__total_pending_tasks}")
            # Start the infinite loop in a separate thread
            self.__current_thread = threading.Thread(
                target=self.execute_task,
                args=(
                    pending_task,
                    self.__get_pending_task,
                ),
            )
            self.__current_thread.daemon = True
            self.__current_thread.start()

    def __execute_task(
        self,
        task_id: str,
        is_img2img: bool,
        task_args: Union[ParsedTaskArgs, ControlTaskArgs, VideoTaskArgs],
        task_type: str = None,
    ):
        if task_type == "control":
            return self.__execute_control_task(task_id, task_args)
        if task_type == "video_text":
            return self.__execute_video_task(task_id, task_args)
        if task_type == "video_ltx":
            return self.__execute_ltx_task(task_id, task_args)

        if task_args.is_ui:
            ui_args = map_named_args_to_ui_task_args_list(task_args.named_args, task_args.script_args, is_img2img)

            return self.__execute_ui_task(task_id, is_img2img, *ui_args)
        else:
            return self.__execute_api_task(
                task_id,
                is_img2img,
                script_args=task_args.script_args,
                **task_args.named_args,
            )

    def __prepare_task_model(self, task_type: Optional[str]):
        if task_type in ("video_text", "video_ltx"):
            self.__prepare_for_video_task()
        else:
            self.__prepare_for_image_task()

    def __wait_for_model_ready(self, timeout: float = 120.0):
        if shared.sd_model is not None and shared.sd_loaded and getattr(shared.sd_model, "sd_checkpoint_info", None) is not None:
            return

        start = time.monotonic()
        while time.monotonic() - start < timeout:
            if shared.sd_model is not None and shared.sd_loaded and getattr(shared.sd_model, "sd_checkpoint_info", None) is not None:
                return
            time.sleep(0.5)

        log.warning("[AgentScheduler] Model not ready after wait; continuing")

    def __prepare_for_video_task(self):
        if self.__last_task_type in ("video_text", "video_ltx"):
            return
        try:
            from modules.video_models import video_load
        except Exception:
            return
        if video_load.loaded_model is not None:
            video_load.loaded_model = None

    def __prepare_for_image_task(self):
        if self.__last_task_type not in ("video_text", "video_ltx"):
            return
        try:
            from modules.video_models import video_load
        except Exception:
            video_load = None
        if video_load is not None and video_load.loaded_model is not None:
            video_load.loaded_model = None
        from modules import sd_models
        sd_models.reload_model_weights()

    def __execute_ui_task(self, task_id: str, is_img2img: bool, *args):
        func = wrap_gradio_call(img2img if is_img2img else txt2img, add_stats=True)

        with queue_lock:
            shared.state.begin()
            progress.start_task(task_id)

            res = None
            try:
                result = func(*args)
                if result[0] is None and hasattr(shared.state, "oom") and shared.state.oom:
                    res = OutOfMemoryError()
                elif "CUDA out of memory" in result[2]:
                    res = OutOfMemoryError()
                else:
                    res = result[1]
            except Exception as e:
                res = e
            finally:
                progress.finish_task(task_id)

            shared.state.end()

            return res

    def __execute_control_task(self, task_id: str, task_args: ControlTaskArgs):
        from modules.control.run import control_run
        from modules import ui_control_helpers as control_helpers
        from modules import images

        if task_args.checkpoint is not None:
            current_checkpoint = getattr(shared.sd_model, "sd_checkpoint_info", None)
            current_title = getattr(current_checkpoint, "title", None)
            if current_title and task_args.checkpoint != current_title:
                log.warning(
                    "[AgentScheduler] Control task checkpoint override is not applied; "
                    "using current model instead of requested checkpoint. "
                    f'requested="{task_args.checkpoint}" current="{current_title}"'
                )
            # TODO: Apply control task checkpoint overrides once the control enqueue UI exposes selection in modernui.

        def deserialize_control_value(value):
            if isinstance(value, list):
                return [deserialize_control_value(v) for v in value]
            if isinstance(value, dict) and not value.get("cls", None):
                return {k: deserialize_control_value(v) for k, v in value.items()}
            return deserialize_image(value)

        input_source = deserialize_control_value(task_args.input_source)
        input_init = deserialize_control_value(task_args.input_init)
        input_mask = deserialize_control_value(task_args.input_mask)

        width = task_args.named_args.get("control_before_resize_width")
        height = task_args.named_args.get("control_before_resize_height")
        resize_mode = task_args.named_args.get("control_before_resize_mode", 1)
        resize_name = task_args.named_args.get("control_before_resize_name", "None")

        def resize_control_value(value):
            # Control updates generation size from input_image.size, so queued image
            # payloads must be normalized to the captured UI size before replay.
            if not isinstance(width, (int, float)) or not isinstance(height, (int, float)):
                return value
            target_width = int(width)
            target_height = int(height)
            if target_width <= 0 or target_height <= 0:
                return value
            if isinstance(value, list):
                return [resize_control_value(v) for v in value]
            if isinstance(value, dict):
                return {k: resize_control_value(v) for k, v in value.items()}
            if isinstance(value, Image.Image) and value.size != (target_width, target_height):
                log.debug(
                    "[AgentScheduler] control input resize: source=%sx%s target=%sx%s mode=%s name=%s",
                    value.width,
                    value.height,
                    target_width,
                    target_height,
                    resize_mode,
                    resize_name,
                )
                return images.resize_image(
                    resize_mode=int(resize_mode or 1),
                    im=value,
                    width=target_width,
                    height=target_height,
                    upscaler_name=resize_name,
                )
            return value

        input_source = resize_control_value(input_source)
        input_init = resize_control_value(input_init)
        input_mask = resize_control_value(input_mask)

        previous_control_state = (
            control_helpers.input_source,
            control_helpers.input_init,
            control_helpers.input_mask,
        )
        control_helpers.input_source = input_source
        control_helpers.input_init = input_init
        control_helpers.input_mask = input_mask

        args = list(task_args.args_values)
        arg_key_counts = {}
        for key in task_args.args_order:
            if key:
                arg_key_counts[key] = arg_key_counts.get(key, 0) + 1

        for idx, key in enumerate(task_args.args_order):
            if key and arg_key_counts.get(key, 0) == 1 and key in task_args.named_args:
                args[idx] = task_args.named_args[key]
        for key in ("control_sampling", "control_sampling_alt"):
            value = task_args.named_args.get(key)
            if isinstance(value, float):
                task_args.named_args[key] = int(value)
        for idx, key in enumerate(task_args.args_order):
            if key in ("control_sampling", "control_sampling_alt"):
                args[idx] = task_args.named_args.get(key)

        res = None
        with queue_lock:
            shared.state.begin()
            progress.start_task(task_id)
            try:
                for res in control_run(
                    task_args.state,
                    [],
                    input_source,
                    input_init,
                    input_mask,
                    task_args.active_tab,
                    True,
                    *args,
                ):
                    pass
            except Exception as e:
                if "CUDA out of memory" in str(e):
                    res = OutOfMemoryError()
                else:
                    res = e
            finally:
                progress.finish_task(task_id)
                shared.state.end()
                # Preserve inputs changed in the UI while this queued task was running.
                if (
                    control_helpers.input_source is input_source
                    and control_helpers.input_init is input_init
                    and control_helpers.input_mask is input_mask
                ):
                    (
                        control_helpers.input_source,
                        control_helpers.input_init,
                        control_helpers.input_mask,
                    ) = previous_control_state

        if isinstance(res, Exception):
            return res

        result_txt = None
        if isinstance(res, (list, tuple)) and len(res) > 4:
            result_txt = res[4]

        return {"result_txt": result_txt}

    def __execute_video_task(self, task_id: str, task_args: VideoTaskArgs):
        from modules.video_models import video_run

        if task_args.checkpoint is not None:
            log.warning(
                "[AgentScheduler] Video task checkpoint override is not applied; "
                f'requested="{task_args.checkpoint}"'
            )

        filtered_order = []
        filtered_values = []
        for idx, key in enumerate(task_args.args_order):
            filtered_order.append(key)
            filtered_values.append(task_args.args_values[idx] if idx < len(task_args.args_values) else None)

        log.debug(
            "[AgentScheduler] video task args: order=%s values=%s has_init=%s has_last=%s mode=%s",
            filtered_order,
            len(filtered_values),
            task_args.named_args.get("has_init_image"),
            task_args.named_args.get("has_last_image"),
            task_args.video_mode,
        )

        for idx, key in enumerate(filtered_order):
            if key not in ("video_image", "video_last"):
                continue
            payload = filtered_values[idx]
            if payload is not None:
                log.debug("[AgentScheduler] video task deserialize %s type=%s", key, type(payload).__name__)
                filtered_values[idx] = deserialize_image(payload)

        args = list(filtered_values)
        for idx, key in enumerate(filtered_order):
            if key and key in task_args.named_args:
                args[idx] = task_args.named_args[key]

        if task_args.named_args.get("has_init_image") or task_args.named_args.get("has_last_image"):
            if "video_denoising_strength" not in task_args.named_args:
                for idx, key in enumerate(filtered_order):
                    if key == "video_denoising_strength" and args[idx] is None:
                        args[idx] = 0.8

        sampler_index = task_args.named_args.get("video_sampling")
        if isinstance(sampler_index, float):
            sampler_index = int(sampler_index)
            for idx, key in enumerate(filtered_order):
                if key == "video_sampling":
                    args[idx] = sampler_index

        func = call_queue.wrap_gradio_gpu_call(
            video_run.generate,
            extra_outputs=[gr.update(), gr.update(), gr.update(), gr.update()],
            name="Video",
        )

        try:
            res = func(*args)
        except Exception as e:
            if "CUDA out of memory" in str(e):
                return OutOfMemoryError()
            return e

        if isinstance(res, Exception):
            return res

        geninfo = None
        video_path = None
        if isinstance(res, (list, tuple)) and len(res) >= 3:
            video_path = res[1]
            geninfo = res[2]
            if isinstance(geninfo, str):
                try:
                    geninfo = json.loads(geninfo)
                except json.JSONDecodeError:
                    geninfo = None

        return {"video": video_path, "geninfo": geninfo}

    def __execute_ltx_task(self, task_id: str, task_args: VideoTaskArgs):
        from modules.ltx import ltx_process

        if task_args.checkpoint is not None:
            log.warning(
                "[AgentScheduler] LTX task checkpoint override is not applied; "
                f'requested="{task_args.checkpoint}"'
            )

        def deserialize_ltx_value(value):
            if isinstance(value, list):
                return [deserialize_ltx_value(v) for v in value]
            if isinstance(value, dict) and value.get("cls") == "FilePath":
                return SimpleNamespace(name=value.get("name"))
            if isinstance(value, dict) and not value.get("cls", None):
                return {k: deserialize_ltx_value(v) for k, v in value.items()}
            return deserialize_image(value)

        def validate_file_path(path: str, label: str):
            if not path:
                return None
            if not os.path.isfile(path):
                return FileNotFoundError(f"LTX {label} file no longer exists: {path}")
            return None

        args = [deserialize_ltx_value(v) for v in task_args.args_values]
        for idx, key in enumerate(task_args.args_order):
            if key and key in task_args.named_args:
                args[idx] = deserialize_ltx_value(task_args.named_args[key])

        condition_video = task_args.named_args.get("ltx_condition_video")
        missing = validate_file_path(condition_video, "condition video")
        if missing is not None:
            return missing

        condition_files = task_args.named_args.get("ltx_condition_batch")
        if isinstance(condition_files, list):
            for item in condition_files:
                if isinstance(item, dict) and item.get("cls") == "FilePath":
                    missing = validate_file_path(item.get("name"), "condition batch")
                    if missing is not None:
                        return missing

        sampler_index = task_args.named_args.get("ltx_sampling")
        if isinstance(sampler_index, float):
            for idx, key in enumerate(task_args.args_order):
                if key == "ltx_sampling":
                    args[idx] = int(sampler_index)

        res = None
        try:
            for res in ltx_process.run_ltx(*args):
                pass
        except Exception as e:
            if "CUDA out of memory" in str(e):
                return OutOfMemoryError()
            return e

        if isinstance(res, Exception):
            return res

        video_path = None
        result_txt = None
        if isinstance(res, (list, tuple)) and len(res) >= 2:
            video_path = res[0]
            result_txt = res[1]
        if not video_path:
            return RuntimeError(result_txt or "LTX generation failed")

        return {"video": video_path, "geninfo": None, "result_txt": result_txt}

    def __execute_api_task(self, task_id: str, is_img2img: bool, **kwargs):
        progress.start_task(task_id)

        res = None
        try:
            result = (
                self.__api.img2imgapi(StableDiffusionImg2ImgProcessingAPI(**kwargs))
                if is_img2img
                else self.__api.text2imgapi(StableDiffusionTxt2ImgProcessingAPI(**kwargs))
            )
            res = result.info
        except Exception as e:
            if "CUDA out of memory" in str(e):
                res = OutOfMemoryError()
            else:
                res = e
        finally:
            progress.finish_task(task_id)

        return res

    def __get_pending_task(self):
        if self.dispose:
            return None

        if self.paused:
            log.info(f"[AgentScheduler] Queue is paused; pending tasks: {self.__pending_task_count()}")
            return None

        # # delete task that are too old
        # retention_days = 30
        # if (
        #     getattr(shared.opts, "queue_history_retention_days", None)
        #     and shared.opts.queue_history_retention_days in task_history_retenion_map
        # ):
        #     retention_days = task_history_retenion_map[shared.opts.queue_history_retention_days]

        # if retention_days > 0:
        #     deleted_rows = task_manager.delete_tasks(before=datetime.now() - timedelta(days=retention_days))
        #     if deleted_rows > 0:
        #         log.debug(f"[AgentScheduler] Deleted {deleted_rows} tasks older than {retention_days} days")

        self.__total_pending_tasks = task_manager.count_tasks(status="pending")

        # get more task if needed
        if self.__total_pending_tasks > 0:
            log.info(f"[AgentScheduler] Total pending tasks: {self.__total_pending_tasks}")
            pending_tasks = task_manager.get_tasks(status="pending", limit=1)
            if len(pending_tasks) > 0:
                return pending_tasks[0]
        else:
            log.info("[AgentScheduler] Task queue is empty")
            self.__run_callbacks("task_cleared")

    def __on_image_saved(self, data: script_callbacks.ImageSaveParams):
        if self.current_task_id is None:
            return

        outpath_grids = shared.opts.outdir_grids or shared.opts.outdir_txt2img_grids
        if data.filename.startswith(outpath_grids):
            self.__saved_images_path.insert(0, data.filename)
        else:
            self.__saved_images_path.append(data.filename)
    
    def __on_completed(self):
        action = getattr(shared.opts, "queue_completion_action", "Do nothing")

        if action == "Do nothing":
            return

        command = None
        if action == "Shut down":
            log.info("[AgentScheduler] Shutting down...")
            if is_windows:
                command = ["shutdown", "/s", "/hybrid", "/t", "0"]
            elif is_macos:
                command = ["osascript", "-e", 'tell application "Finder" to shut down']
            else:
                command = ["systemctl", "poweroff"]
        elif action == "Restart":
            log.info("[AgentScheduler] Restarting...")
            if is_windows:
                command = ["shutdown", "/r", "/t", "0"]
            elif is_macos:
                command = ["osascript", "-e", 'tell application "Finder" to restart']
            else:
                command = ["systemctl", "reboot"]
        elif action == "Sleep":
            log.info("[AgentScheduler] Sleeping...")
            if is_windows:
                if not ctypes.windll.PowrProf.SetSuspendState(False, False, False):
                    print(f"Couldn't sleep: {ctypes.GetLastError()}")
            elif is_macos:
                command = ["osascript", "-e", 'tell application "Finder" to sleep']
            else:
                command = ["sh", "-c", 'systemctl hybrid-sleep || (echo "Couldn\'t hybrid sleep, will try to suspend instead: $?"; systemctl suspend)']
        elif action == "Hibernate":
            log.info("[AgentScheduler] Hibernating...")
            if is_windows:
                command = ["shutdown", "/h"]
            elif is_macos:
                command = ["osascript", "-e", 'tell application "Finder" to sleep']
            else:
                command = ["systemctl", "hibernate"]
        elif action == "Stop webui":
            log.info("[AgentScheduler] Stopping webui...")
            _exit(0)

        if command:
            subprocess.Popen(command)

        if action in {"Shut down", "Restart"}:
            _exit(0)

    def on_task_registered(self, callback: Callable):
        """Callback when a task is registered

        Callback signature: callback(task_id: str, is_img2img: bool, is_ui: bool, args: Dict)
        """

        self.script_callbacks["task_registered"].append(callback)

    def on_task_started(self, callback: Callable):
        """Callback when a task is started

        Callback signature: callback(task_id: str, is_img2img: bool, is_ui: bool)
        """

        self.script_callbacks["task_started"].append(callback)

    def on_task_finished(self, callback: Callable):
        """Callback when a task is finished

        Callback signature: callback(task_id: str, is_img2img: bool, is_ui: bool, status: TaskStatus, result: Dict)
        """

        self.script_callbacks["task_finished"].append(callback)

    def on_task_cleared(self, callback: Callable):
        self.script_callbacks["task_cleared"].append(callback)

    def __run_callbacks(self, name: str, *args, **kwargs):
        for callback in self.script_callbacks[name]:
            callback(*args, **kwargs)


def get_instance(block) -> TaskRunner:
    if TaskRunner.instance is None:
        if block is not None:
            txt2img_submit_button = get_component_by_elem_id(block, "txt2img_generate")
            UiControlNetUnit = detect_control_net(block, txt2img_submit_button)
            TaskRunner(UiControlNetUnit)
        else:
            TaskRunner()

        if not hasattr(script_callbacks, "on_before_reload"):
            log.warning(
                "*****************************************************************************************\n"
                + "[AgentScheduler] YOUR SD WEBUI IS OUTDATED AND AGENT SCHEDULER WILL NOT WORKING PROPERLY."
                + "*****************************************************************************************\n",
            )
        else:

            def on_before_reload():
                # Tell old instance to stop
                TaskRunner.instance.dispose = True
                # force recreate the instance
                TaskRunner.instance = None

            script_callbacks.on_before_reload(on_before_reload)

    return TaskRunner.instance
