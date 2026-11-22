"""向本机 VRChat 发送三个固定测试追踪点。"""

import socket
import time

from vrc_osc import DESTINATION, tracker_packet

POSITIONS = (
    (0.0, 1.0, 0.0),    # 腰
    (-0.15, 0.05, 0.0),  # 左脚
    (0.15, 0.05, 0.0),   # 右脚
)


def send_test_trackers(destination=DESTINATION, repeats=100):
    packets = []
    for tracker, position in enumerate(POSITIONS, start=1):
        packets.append(tracker_packet(tracker, "position", position))
        packets.append(tracker_packet(tracker, "rotation", (0.0, 0.0, 0.0)))

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        for _ in range(repeats):
            for packet in packets:
                sender.sendto(packet, destination)
            time.sleep(0.2)


def main():
    print("正在向本机 VRChat 发送三组测试坐标，约 20 秒。请查看 OSC Debug。", flush=True)
    try:
        send_test_trackers()
    except KeyboardInterrupt:
        print("\n已停止发送。")
    except OSError as error:
        raise SystemExit(f"发送失败：{error}") from None
    else:
        print("发送结束。请以 VRChat 的 OSC Debug 画面确认是否收到。")


if __name__ == "__main__":
    main()
