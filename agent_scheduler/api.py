import io
import os
import json
import base64
import mimetypes
import requests
import threading
from uuid import uuid4
from zipfile import ZipFile
from pathlib import Path
from secrets import compare_digest
from typing import Any, Optional, Dict, List
from datetime import datetime, timezone
from collections import defaultdict
from gradio.routes import App
from PIL import Image
from fastapi import Depends
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.exceptions import HTTPException
from pydantic import BaseModel

from modules import shared, progress, sd_models, sd_samplers

from .db import Task, TaskStatus, task_manager
from .models import (
    Txt2ImgApiTaskArgs,
    Img2ImgApiTaskArgs,
    QueueTaskResponse,
    QueueStatusResponse,
    HistoryResponse,
    TaskModel,
    UpdateTaskArgs,
)
from .task_runner import TaskRunner
from .helpers import log, request_with_retry, get_current_task_id
from .task_helpers import encode_image_to_base64, img2img_image_args_by_mode


def api_callback(callback_url: str, task_id: str, status: TaskStatus, images: list):
    files = []
    for img in images:
        img_path = Path(img)
        ext = img_path.suffix.lower()
        content_type = f"image/{ext[1:]}"
        files.append(
            (
                "files",
                (img_path.name, open(os.path.abspath(img), "rb"), content_type),
            )
        )

    return requests.post(
        callback_url,
        timeout=60,
        data={"task_id": task_id, "status": status.value},
        files=files,
    )


def on_task_finished(
    task_id: str,
    task: Task,
    status: TaskStatus = None,
    result: dict = None,
    **_,
):
    # handle api task callback
    if not task.api_task_callback:
        return

    upload = lambda: api_callback(
        task.api_task_callback,
        task_id=task_id,
        status=status,
        images=result["images"],
    )

    request_with_retry(upload)


def regsiter_apis(app: App, task_runner: TaskRunner):
    api_credentials = {}
    deps = None

    def auth(credentials: HTTPBasicCredentials = Depends(HTTPBasic())):
        if credentials.username in api_credentials:
            if compare_digest(credentials.password, api_credentials[credentials.username]):
                return True

        raise HTTPException(
            status_code=401, detail="Incorrect username or password", headers={"WWW-Authenticate": "Basic"}
        )

    if shared.cmd_opts.api_auth:
        api_credentials = {}

        for cred in shared.cmd_opts.api_auth.split(","):
            user, password = cred.split(":")
            api_credentials[user] = password

        deps = [Depends(auth)]

    log.info("[AgentScheduler] Registering APIs")

    @app.get("/agent-scheduler/v1/samplers", response_model=List[str])
    def get_samplers():
        return [sampler[0] for sampler in sd_samplers.all_samplers]

    @app.get("/agent-scheduler/v1/sd-models", response_model=List[str])
    def get_sd_models():
        return [x.title for x in sd_models.checkpoints_list.values()]

    @app.post("/agent-scheduler/v1/queue/txt2img", response_model=QueueTaskResponse, dependencies=deps)
    def queue_txt2img(body: Txt2ImgApiTaskArgs):
        task_id = str(uuid4())
        args = body.dict()
        checkpoint = args.pop("checkpoint", None)
        vae = args.pop("vae", None)
        args["force_task_id"] = task_id
        callback_url = args.pop("callback_url", None)
        task = task_runner.register_api_task(
            task_id,
            api_task_id=None,
            is_img2img=False,
            args=args,
            checkpoint=checkpoint,
            vae=vae,
        )
        if callback_url:
            task.api_task_callback = callback_url
            task_manager.update_task(task)

        task_runner.execute_pending_tasks_threading()

        return QueueTaskResponse(task_id=task_id)

    @app.post("/agent-scheduler/v1/queue/img2img", response_model=QueueTaskResponse, dependencies=deps)
    def queue_img2img(body: Img2ImgApiTaskArgs):
        task_id = str(uuid4())
        args = body.dict()
        checkpoint = args.pop("checkpoint", None)
        args["force_task_id"] = task_id
        vae = args.pop("vae", None)
        callback_url = args.pop("callback_url", None)
        task = task_runner.register_api_task(
            task_id,
            api_task_id=None,
            is_img2img=True,
            args=args,
            checkpoint=checkpoint,
            vae=vae,
        )
        if callback_url:
            task.api_task_callback = callback_url
            task_manager.update_task(task)

        task_runner.execute_pending_tasks_threading()

        return QueueTaskResponse(task_id=task_id)

    def as_number(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def as_int(value):
        number = as_number(value)
        return int(number) if number is not None else None

    def has_resize_method(value):
        return value not in (None, "", "None")

    def scaled_input_size(width, height, scale):
        width = as_number(width)
        height = as_number(height)
        scale = as_number(scale)
        if width is None or height is None or scale is None:
            return None
        return int(width * scale), int(height * scale)

    def format_task_args(task):
        if task.type == "control":
            try:
                control_args = TaskRunner.instance.parse_control_task_args(task)
            except ValueError:
                return {
                    "checkpoint": None,
                    "prompt": "",
                    "negative_prompt": "",
                    "sampler_name": None,
                    "steps": None,
                    "cfg_scale": None,
                    "width": None,
                    "height": None,
                    "n_iter": None,
                    "batch_size": None,
                    "control_mode": None,
                }
            args_map = control_args.named_args or {}
            sampler_index = args_map.get("control_sampling", None)
            if isinstance(sampler_index, float):
                sampler_index = int(sampler_index)
            sampler_name = None
            if isinstance(sampler_index, int):
                sd_samplers.set_samplers()
                if 0 <= sampler_index < len(sd_samplers.samplers):
                    sampler_name = sd_samplers.samplers[sampler_index].name
            width = args_map.get("control_before_resize_width", None)
            height = args_map.get("control_before_resize_height", None)
            selected_scale_tab = args_map.get("control_before_selected_scale_tab", None)
            scale_by = as_number(args_map.get("control_before_scale", 1))
            if (
                (as_int(selected_scale_tab) == 1 or (selected_scale_tab is None and scale_by is not None and scale_by != 1))
                and has_resize_method(args_map.get("control_before_resize_name", None))
                and control_args.input_width is not None
                and control_args.input_height is not None
            ):
                effective_size = scaled_input_size(
                    control_args.input_width,
                    control_args.input_height,
                    args_map.get("control_before_scale", 1),
                )
                if effective_size is not None:
                    width, height = effective_size
            return {
                "checkpoint": control_args.checkpoint,
                "prompt": args_map.get("control_prompt", ""),
                "negative_prompt": args_map.get("control_neg_prompt", ""),
                "sampler_name": sampler_name,
                "steps": args_map.get("control_steps", None),
                "cfg_scale": args_map.get("control_cfg_scale", None),
                "width": width,
                "height": height,
                "n_iter": args_map.get("control_batch_count", None),
                "batch_size": args_map.get("control_batch_size", None),
                "control_mode": control_args.control_mode,
                "input_thumbnail": control_args.input_thumbnail,
            }
        if task.type == "video_text":
            try:
                video_args = TaskRunner.instance.parse_video_task_args(task)
            except ValueError:
                return {
                    "checkpoint": None,
                    "prompt": "",
                    "negative_prompt": "",
                    "sampler_name": None,
                    "steps": None,
                    "cfg_scale": None,
                    "width": None,
                    "height": None,
                    "frames": None,
                    "video_mode": None,
                }
            args_map = video_args.named_args or {}
            sampler_index = args_map.get("video_sampling", None)
            if isinstance(sampler_index, float):
                sampler_index = int(sampler_index)
            sampler_name = None
            if isinstance(sampler_index, int):
                sd_samplers.set_samplers()
                if 0 <= sampler_index < len(sd_samplers.samplers):
                    sampler_name = sd_samplers.samplers[sampler_index].name
            return {
                "checkpoint": None,
                "prompt": args_map.get("video_prompt", ""),
                "negative_prompt": args_map.get("video_neg_prompt", ""),
                "sampler_name": sampler_name,
                "steps": args_map.get("video_steps", None),
                "cfg_scale": args_map.get("video_guidance_scale", None),
                "width": args_map.get("video_width", None),
                "height": args_map.get("video_height", None),
                "frames": args_map.get("video_frames", None),
                "video_mode": video_args.video_mode,
                "video_engine": args_map.get("video_engine", None),
                "video_model": args_map.get("video_model", None),
                "has_init_image": bool(args_map.get("has_init_image", False)),
                "has_last_image": bool(args_map.get("has_last_image", False)),
                "input_thumbnail": args_map.get("input_thumbnail", None),
            }
        if task.type == "video_ltx":
            try:
                video_args = TaskRunner.instance.parse_video_task_args(task)
            except ValueError:
                return {
                    "checkpoint": None,
                    "prompt": "",
                    "negative_prompt": "",
                    "sampler_name": None,
                    "steps": None,
                    "cfg_scale": None,
                    "width": None,
                    "height": None,
                    "frames": None,
                    "video_mode": None,
                }
            args_map = video_args.named_args or {}
            sampler_index = args_map.get("ltx_sampling", None)
            if isinstance(sampler_index, float):
                sampler_index = int(sampler_index)
            sampler_name = None
            if isinstance(sampler_index, int):
                sd_samplers.set_samplers()
                if 0 <= sampler_index < len(sd_samplers.samplers):
                    sampler_name = sd_samplers.samplers[sampler_index].name
            return {
                "checkpoint": None,
                "prompt": args_map.get("video_prompt", ""),
                "negative_prompt": args_map.get("video_neg_prompt", ""),
                "sampler_name": sampler_name,
                "steps": args_map.get("ltx_steps", None),
                "cfg_scale": args_map.get("ltx_guidance_scale", None),
                "width": args_map.get("ltx_width", None),
                "height": args_map.get("ltx_height", None),
                "frames": args_map.get("ltx_frames", None),
                "video_mode": video_args.video_mode,
                "ltx_model": args_map.get("ltx_model", None),
                "input_thumbnail": args_map.get("input_thumbnail", None),
            }
        task_args = TaskRunner.instance.parse_task_args(task, deserialization=False)
        named_args = task_args.named_args
        named_args["checkpoint"] = task_args.checkpoint
        if task.type == "img2img":
            selected_scale_tab = named_args.get("selected_scale_tab", None)
            if (
                as_int(selected_scale_tab) == 1
                and as_int(named_args.get("resize_mode", 0)) != 0
                and named_args.get("input_width", None) is not None
                and named_args.get("input_height", None) is not None
            ):
                effective_size = scaled_input_size(
                    named_args.get("input_width", None),
                    named_args.get("input_height", None),
                    named_args.get("scale_by", 1),
                )
                if effective_size is not None:
                    named_args["width"], named_args["height"] = effective_size
        # remove unused args to reduce payload size
        named_args.pop("alwayson_scripts", None)
        named_args.pop("script_args", None)
        named_args.pop("init_images", None)
        for image_args in img2img_image_args_by_mode.values():
            for keys in image_args:
                named_args.pop(keys[0], None)
        return named_args

    @app.get("/agent-scheduler/v1/queue", response_model=QueueStatusResponse, dependencies=deps)
    def queue_status_api(limit: int = 20, offset: int = 0):
        current_task_id = get_current_task_id()
        total_pending_tasks = task_manager.count_tasks(status="pending")
        pending_tasks = task_manager.get_tasks(status=TaskStatus.PENDING, limit=limit, offset=offset)
        position = offset
        parsed_tasks = []
        for task in pending_tasks:
            params = format_task_args(task)
            task_data = task.dict()
            task_data["params"] = params
            if task.id == current_task_id:
                task_data["status"] = "running"

            task_data["position"] = position
            parsed_tasks.append(TaskModel(**task_data))
            position += 1

        return QueueStatusResponse(
            current_task_id=current_task_id,
            pending_tasks=parsed_tasks,
            total_pending_tasks=total_pending_tasks,
            paused=TaskRunner.instance.paused,
        )

    @app.get("/agent-scheduler/v1/export")
    def export_queue(limit: int = 1000, offset: int = 0):
        pending_tasks = task_manager.get_tasks(status=TaskStatus.PENDING, limit=limit, offset=offset)
        pending_tasks = [Task.from_table(t).to_json() for t in pending_tasks]
        return pending_tasks

    class StringRequestBody(BaseModel):
        content: str

    @app.post("/agent-scheduler/v1/import")
    def import_queue(queue: StringRequestBody):
        try:
            objList = json.loads(queue.content)
            taskList: List[Task] = []
            for obj in objList:
                if "id" not in obj or not obj["id"] or obj["id"] == "":
                    obj["id"] = str(uuid4())
                obj["result"] = None
                obj["status"] = TaskStatus.PENDING
                task = Task.from_json(obj)
                taskList.append(task)

            for task in taskList:
                exists = task_manager.get_task(task.id)
                if exists:
                    task_manager.update_task(task)
                else:
                    task_manager.add_task(task)
            return {"success": True, "message": "Queue imported"}
        except Exception as e:
            print(e)
            return {"success": False, "message": "Import Failed"}

    @app.get("/agent-scheduler/v1/history", response_model=HistoryResponse, dependencies=deps)
    def history_api(status: str = None, limit: int = 20, offset: int = 0):
        bookmarked = True if status == "bookmarked" else None
        if not status or status == "all" or bookmarked:
            status = [
                TaskStatus.DONE,
                TaskStatus.FAILED,
                TaskStatus.INTERRUPTED,
            ]

        total = task_manager.count_tasks(status=status)
        tasks = task_manager.get_tasks(
            status=status,
            bookmarked=bookmarked,
            limit=limit,
            offset=offset,
            order="desc",
        )
        parsed_tasks = []
        for task in tasks:
            params = format_task_args(task)
            task_data = task.dict()
            task_data["params"] = params
            parsed_tasks.append(TaskModel(**task_data))

        return HistoryResponse(
            total=total,
            tasks=parsed_tasks,
        )

    @app.get("/agent-scheduler/v1/task/{id}", dependencies=deps)
    def get_task(id: str):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        params = format_task_args(task)
        task_data = task.dict()
        task_data["params"] = params
        if task.id == get_current_task_id():
            task_data["status"] = "running"
        if task_data["status"] == TaskStatus.PENDING:
            task_data["position"] = task_manager.get_task_position(id)

        return {"success": True, "data": TaskModel(**task_data)}

    @app.get("/agent-scheduler/v1/task/{id}/position", dependencies=deps)
    def get_task_position(id: str):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        position = None if task.status != TaskStatus.PENDING else task_manager.get_task_position(id)
        return {"success": True, "data": {"status": task.status, "position": position}}

    @app.put("/agent-scheduler/v1/task/{id}", dependencies=deps)
    def update_task(id: str, body: UpdateTaskArgs):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        should_save = False
        if body.name is not None:
            task.name = body.name
            should_save = True

        if body.checkpoint or body.params:
            params: Dict = json.loads(task.params)
            if task.type == "control":
                named_args = params.get("args", {})
                args_order = params.get("args_order", [])
                args_values = params.get("args_values", [])

                def set_arg_value(key: str, value: Any):
                    if key in args_order:
                        idx = args_order.index(key)
                        if len(args_values) <= idx:
                            args_values.extend([None] * (idx + 1 - len(args_values)))
                        args_values[idx] = value

                if body.params:
                    if "prompt" in body.params:
                        named_args["control_prompt"] = body.params["prompt"]
                        set_arg_value("control_prompt", body.params["prompt"])
                    if "negative_prompt" in body.params:
                        named_args["control_neg_prompt"] = body.params["negative_prompt"]
                        set_arg_value("control_neg_prompt", body.params["negative_prompt"])
                    if "steps" in body.params:
                        named_args["control_steps"] = body.params["steps"]
                        set_arg_value("control_steps", body.params["steps"])
                    if "cfg_scale" in body.params:
                        named_args["control_cfg_scale"] = body.params["cfg_scale"]
                        set_arg_value("control_cfg_scale", body.params["cfg_scale"])
                    sampler_name = body.params.get("sampler_name", None)
                    if sampler_name is not None:
                        sd_samplers.set_samplers()
                        sampler_index = next(
                            (i for i, s in enumerate(sd_samplers.samplers) if s.name == sampler_name),
                            0,
                        )
                        named_args["control_sampling"] = sampler_index
                        set_arg_value("control_sampling", sampler_index)
                params["args"] = named_args
                params["args_values"] = args_values
            elif task.type == "video_text":
                named_args = params.get("args", {})
                args_order = params.get("args_order", [])
                args_values = params.get("args_values", [])

                def set_arg_value(key: str, value: Any):
                    if key in args_order:
                        idx = args_order.index(key)
                        if len(args_values) <= idx:
                            args_values.extend([None] * (idx + 1 - len(args_values)))
                        args_values[idx] = value

                if body.params:
                    if "prompt" in body.params:
                        named_args["video_prompt"] = body.params["prompt"]
                        set_arg_value("video_prompt", body.params["prompt"])
                    if "negative_prompt" in body.params:
                        named_args["video_neg_prompt"] = body.params["negative_prompt"]
                        set_arg_value("video_neg_prompt", body.params["negative_prompt"])
                    if "steps" in body.params:
                        named_args["video_steps"] = body.params["steps"]
                        set_arg_value("video_steps", body.params["steps"])
                    if "cfg_scale" in body.params:
                        named_args["video_guidance_scale"] = body.params["cfg_scale"]
                        set_arg_value("video_guidance_scale", body.params["cfg_scale"])
                    sampler_name = body.params.get("sampler_name", None)
                    if sampler_name is not None:
                        sd_samplers.set_samplers()
                        sampler_index = next(
                            (i for i, s in enumerate(sd_samplers.samplers) if s.name == sampler_name),
                            0,
                        )
                        named_args["video_sampling"] = sampler_index
                        set_arg_value("video_sampling", sampler_index)
                params["args"] = named_args
                params["args_values"] = args_values
            elif task.type == "video_ltx":
                named_args = params.get("args", {})
                args_order = params.get("args_order", [])
                args_values = params.get("args_values", [])

                def set_arg_value(key: str, value: Any):
                    if key in args_order:
                        idx = args_order.index(key)
                        if len(args_values) <= idx:
                            args_values.extend([None] * (idx + 1 - len(args_values)))
                        args_values[idx] = value

                if body.params:
                    if "prompt" in body.params:
                        named_args["video_prompt"] = body.params["prompt"]
                        set_arg_value("video_prompt", body.params["prompt"])
                    if "negative_prompt" in body.params:
                        named_args["video_neg_prompt"] = body.params["negative_prompt"]
                        set_arg_value("video_neg_prompt", body.params["negative_prompt"])
                    if "steps" in body.params:
                        named_args["ltx_steps"] = body.params["steps"]
                        set_arg_value("ltx_steps", body.params["steps"])
                    if "cfg_scale" in body.params:
                        named_args["ltx_guidance_scale"] = body.params["cfg_scale"]
                        set_arg_value("ltx_guidance_scale", body.params["cfg_scale"])
                    sampler_name = body.params.get("sampler_name", None)
                    if sampler_name is not None:
                        sd_samplers.set_samplers()
                        sampler_index = next(
                            (i for i, s in enumerate(sd_samplers.samplers) if s.name == sampler_name),
                            0,
                        )
                        named_args["ltx_sampling"] = sampler_index
                        set_arg_value("ltx_sampling", sampler_index)
                params["args"] = named_args
                params["args_values"] = args_values
            else:
                if body.checkpoint is not None:
                    params["checkpoint"] = body.checkpoint
                if body.params is not None:
                    params["args"].update(body.params)

            if body.checkpoint is not None and task.type == "control":
                params["checkpoint"] = body.checkpoint
            if body.checkpoint is not None and task.type == "video_text":
                params["checkpoint"] = body.checkpoint

            task.params = json.dumps(params)
            should_save = True

        if should_save:
            task_manager.update_task(task)

        return {"success": True, "message": "Task updated."}

    @app.post("/agent-scheduler/v1/run/{id}", dependencies=deps, deprecated=True)
    @app.post("/agent-scheduler/v1/task/{id}/run", dependencies=deps)
    def run_task(id: str):
        running_id = get_current_task_id()
        if running_id is not None:
            if running_id == id:
                return {"success": False, "message": "Task is running"}
            else:
                # move task up in queue
                task_manager.prioritize_task(id, 0)
                return {
                    "success": True,
                    "message": "Task is scheduled to run next",
                }
        else:
            # run task
            task = task_manager.get_task(id)
            current_thread = threading.Thread(
                target=TaskRunner.instance.execute_task,
                args=(
                    task,
                    lambda: None,
                ),
            )
            current_thread.daemon = True
            current_thread.start()

            return {"success": True, "message": "Task is executing"}

    @app.post("/agent-scheduler/v1/requeue/{id}", dependencies=deps, deprecated=True)
    @app.post("/agent-scheduler/v1/task/{id}/requeue", dependencies=deps)
    def requeue_task(id: str):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        task.id = str(uuid4())
        task.result = None
        task.status = TaskStatus.PENDING
        task.bookmarked = False
        task.name = f"Copy of {task.name}" if task.name else None
        task_manager.add_task(task)
        task_runner.execute_pending_tasks_threading()

        return {"success": True, "message": "Task requeued"}

    @app.post("/agent-scheduler/v1/task/requeue-failed", dependencies=deps)
    def requeue_failed_tasks():
        failed_tasks = task_manager.get_tasks(status=TaskStatus.FAILED)
        if (len(failed_tasks)) == 0:
            return {"success": False, "message": "No failed tasks"}

        for task in failed_tasks:
            task.status = TaskStatus.PENDING
            task.result = None
            task.priority = int(datetime.now(timezone.utc).timestamp() * 1000)
            task_manager.update_task(task)

        return {"success": True, "message": f"Requeued {len(failed_tasks)} failed tasks"}

    @app.post("/agent-scheduler/v1/delete/{id}", dependencies=deps, deprecated=True)
    @app.delete("/agent-scheduler/v1/task/{id}", dependencies=deps)
    def delete_task(id: str):
        if get_current_task_id() == id:
            shared.state.interrupt()
            task_runner.interrupted = id
            return {"success": True, "message": "Task interrupted"}

        task_manager.delete_task(id)
        return {"success": True, "message": "Task deleted"}

    @app.post("/agent-scheduler/v1/move/{id}/{over_id}", dependencies=deps, deprecated=True)
    @app.post("/agent-scheduler/v1/task/{id}/move/{over_id}", dependencies=deps)
    def move_task(id: str, over_id: str):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        if over_id == "top":
            task_manager.prioritize_task(id, 0)
            return {"success": True, "message": "Task moved to top"}
        elif over_id == "bottom":
            task_manager.prioritize_task(id, -1)
            return {"success": True, "message": "Task moved to bottom"}
        else:
            over_task = task_manager.get_task(over_id)
            if over_task is None:
                return {"success": False, "message": "Task not found"}

            task_manager.prioritize_task(id, over_task.priority)
            return {"success": True, "message": "Task moved"}

    @app.post("/agent-scheduler/v1/bookmark/{id}", dependencies=deps, deprecated=True)
    @app.post("/agent-scheduler/v1/task/{id}/bookmark", dependencies=deps)
    def pin_task(id: str):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        task.bookmarked = True
        task_manager.update_task(task)
        return {"success": True, "message": "Task bookmarked"}

    @app.post("/agent-scheduler/v1/unbookmark/{id}", dependencies=deps, deprecated=True)
    @app.post("/agent-scheduler/v1/task/{id}/unbookmark")
    def unpin_task(id: str):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        task.bookmarked = False
        task_manager.update_task(task)
        return {"success": True, "message": "Task unbookmarked"}

    @app.post("/agent-scheduler/v1/rename/{id}", dependencies=deps, deprecated=True)
    @app.post("/agent-scheduler/v1/task/{id}/rename", dependencies=deps)
    def rename_task(id: str, name: str):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        task.name = name
        task_manager.update_task(task)
        return {"success": True, "message": "Task renamed."}

    @app.get("/agent-scheduler/v1/results/{id}", dependencies=deps, deprecated=True)
    @app.get("/agent-scheduler/v1/task/{id}/results", dependencies=deps)
    def get_task_results(id: str, zip: Optional[bool] = False):
        task = task_manager.get_task(id)
        if task is None:
            return {"success": False, "message": "Task not found"}

        if task.status != TaskStatus.DONE:
            return {"success": False, "message": f"Task is {task.status}"}

        if task.result is None:
            return {"success": False, "message": "Task result is not available"}

        result: dict = json.loads(task.result)
        infotexts = result.get("infotexts", None)
        if infotexts is None:
            geninfo = result.get("geninfo", {})
            infotexts = geninfo.get("infotexts", defaultdict(lambda: ""))

        if zip:
            zip_buffer = io.BytesIO()

            # Create a new zip file in the in-memory buffer
            with ZipFile(zip_buffer, "w") as zip_file:
                # Loop through the files in the directory and add them to the zip file
                for image in result["images"]:
                    if Path(image).is_file():
                        zip_file.write(Path(image), Path(image).name)

            # Reset the buffer position to the beginning to avoid truncation issues
            zip_buffer.seek(0)

            # Return the in-memory buffer as a streaming response with the appropriate headers
            return StreamingResponse(
                zip_buffer,
                media_type="application/zip",
                headers={"Content-Disposition": f"attachment; filename=results-{id}.zip"},
            )
        else:
            data = [
                {
                    "image": encode_image_to_base64(Image.open(image)),
                    "infotext": infotexts[i],
                }
                for i, image in enumerate(result["images"])
                if Path(image).is_file()
            ]

            return {"success": True, "data": data}

    @app.get("/agent-scheduler/v1/task/{id}/video", dependencies=deps)
    def get_task_video(id: str):
        task = task_manager.get_task(id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        if task.status != TaskStatus.DONE:
            raise HTTPException(status_code=409, detail=f"Task is {task.status}")
        if task.result is None:
            raise HTTPException(status_code=404, detail="Task result is not available")

        result: dict = json.loads(task.result)
        video = result.get("video", None)
        if not video or not Path(video).is_file():
            raise HTTPException(status_code=404, detail="Task video is not available")

        media_type = mimetypes.guess_type(video)[0] or "video/mp4"
        return FileResponse(
            video,
            media_type=media_type,
            headers={"Content-Disposition": f'inline; filename="{Path(video).name}"'},
        )

    @app.post("/agent-scheduler/v1/pause", dependencies=deps, deprecated=True)
    @app.post("/agent-scheduler/v1/queue/pause", dependencies=deps)
    def pause_queue():
        shared.opts.queue_paused = True
        return {"success": True, "message": "Queue paused."}

    @app.post("/agent-scheduler/v1/resume", dependencies=deps, deprecated=True)
    @app.post("/agent-scheduler/v1/queue/resume", dependencies=deps)
    def resume_queue():
        shared.opts.queue_paused = False
        TaskRunner.instance.execute_pending_tasks_threading()
        return {"success": True, "message": "Queue resumed."}

    @app.post("/agent-scheduler/v1/queue/clear", dependencies=deps)
    def clear_queue():
        task_manager.delete_tasks(status=TaskStatus.PENDING)
        return {"success": True, "message": "Queue cleared."}

    @app.post("/agent-scheduler/v1/history/clear", dependencies=deps)
    def clear_history():
        task_manager.delete_tasks(
            status=[
                TaskStatus.DONE,
                TaskStatus.FAILED,
                TaskStatus.INTERRUPTED,
            ]
        )
        return {"success": True, "message": "History cleared."}

    task_runner.on_task_finished(on_task_finished)
