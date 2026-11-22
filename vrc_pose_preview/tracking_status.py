"""读取本机 VRChat 的实时追踪状态和最近一次校准记录。"""

from contextlib import closing
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import re


LOG_DIR = Path.home() / "AppData" / "LocalLow" / "VRChat" / "VRChat"
ADVERTISEMENT = re.compile(r"Advertising Service (VRChat-Client-[\w-]+) of type OSCQuery on (\d+)\b")
BINDING = re.compile(r"\[OSC\] Avatar calibration for tracker: OSCTracker(\d+) as\b")
MANAGER = "[VRCTrackingManager] [IK Debug Log] "
PROJECT_POINTS = {1: "腰", 2: "左脚", 3: "右脚"}
TRACKING_MODES = {
    3: "游戏未报告双脚追踪。",
    4: "游戏还没有同时用上左右脚。",
    5: "游戏已用上双脚，腰部未计入。",
    6: "游戏已用上左右脚。",
}


def read_session(log):
    service = None
    last_calibration = None
    binding_time = None
    points = set()
    for line in log:
        if " of type OSCQuery on " in line:
            match = ADVERTISEMENT.search(line)
            if match and 0 < int(match[2]) <= 65535:
                service = match[1], int(match[2])
        elif MANAGER + "Applying calibration to avatar..." in line:
            binding_time = line[:19]
            points = set()
        elif MANAGER + "Clearing all calibrated trackers..." in line:
            binding_time = None
        elif binding_time is not None:
            if MANAGER + "Restore tracking..." in line:
                last_calibration = binding_time, sorted(points)
                binding_time = None
            else:
                match = BINDING.search(line)
                if match:
                    points.add(int(match[1]))
    return service, last_calibration


def query_json(client, path):
    client.request("GET", path, headers={"Accept": "application/json"})
    with client.getresponse() as response:
        if response.status != 200:
            raise ValueError("状态接口暂不可用")
        result = json.load(response)
        if not isinstance(result, dict):
            raise ValueError("状态接口未返回对象")
        return result


def current_tracking_type(service_name, port):
    with closing(HTTPConnection("127.0.0.1", port, timeout=3)) as client:
        # 游戏重启后端口会变。先核对服务名称，避免把旧端口的结果当成本次状态。
        if query_json(client, "/?HOST_INFO").get("NAME") != service_name:
            raise ValueError("端口与本次游戏会话不匹配")
        values = query_json(client, "/avatar/parameters/TrackingType?VALUE").get("VALUE")
        if not isinstance(values, list) or len(values) != 1 or type(values[0]) is not int:
            raise ValueError("当前角色未返回追踪点数")
        return values[0]


def main():
    try:
        latest = max(LOG_DIR.glob("output_log_*.txt"), default=None)
        if latest is None:
            print("还没找到本机 VRChat 日志。进入电脑版 VRChat 后再打开查询。")
            return 1
        with latest.open(encoding="utf-8-sig", errors="replace") as log:
            service, calibration = read_session(log)
    except OSError:
        print("暂时读不到本机 VRChat 日志，稍后再打开查询。")
        return 1

    mode = None
    if service is not None:
        try:
            mode = current_tracking_type(*service)
        except (OSError, HTTPException, ValueError):
            pass
    if mode is None:
        print("暂时读不到实时状态。请确认电脑版 VRChat 已打开、OSC 已启用，再打开查询。")
    else:
        detail = TRACKING_MODES.get(mode, "此状态暂时不能判定双脚是否已绑定。")
        print(f"游戏当前报告 TrackingType = {mode}。{detail}")

    if calibration is None:
        print("本次游戏日志里还没有完整的校准绑定记录。")
    else:
        timestamp, points = calibration
        labels = [PROJECT_POINTS.get(point, f"OSC {point} 号") for point in points]
        label = "、".join(labels) or "无 OSC 点绑定记录"
        print(f"{timestamp} 校准时游戏采用的摄像头追踪点　{label}")
        missing_feet = [PROJECT_POINTS[point] for point in (2, 3) if point not in points]
        if missing_feet:
            print("这次未采用的脚部输入　" + "、".join(missing_feet))
    return int(mode is None)


if __name__ == "__main__":
    raise SystemExit(main())
