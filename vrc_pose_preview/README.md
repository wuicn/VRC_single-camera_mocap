# VRChat 单摄像头动捕预览

站在摄像头前，窗口会标出髋部中点和左右脚踝。`Tracking 3/3` 表示这一帧三个点都达到了可见度阈值。脚跟和前脚掌同时可见时，预览会画出蓝色短线。某个点短暂丢失时，原位置会以黄色空心圈保留不到 0.25 秒，计入 `Held`。如果模型这帧没有检出人体姿态，状态会显示 `No pose`。按 Esc 退出。

## 在 Windows 运行

本机已经准备好虚拟环境和模型，在此目录执行下面最后一条命令即可。若在另一台电脑上使用，可以用 Python 3.12 执行整组命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
curl.exe -fL "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task" -o pose_landmarker_full.task
.\.venv\Scripts\python.exe preview.py
```

默认优先选实体摄像头。在这台电脑上当前是 `1: HD Webcam`。可用以下命令重新查看设备名称和编号。

```powershell
.\.venv\Scripts\python.exe preview.py --list-cameras
```

如果要使用手机，先让 DroidCam 电脑端显示手机的实时画面，再用 `--camera` 选择对应的编号。这台电脑当前的 DroidCam 编号是 `0`。 [DroidCam 连接帮助](https://droidcam.app/help/)

```powershell
.\.venv\Scripts\python.exe preview.py --camera 0
```

程序默认优先加载完整模型。如果画面明显延迟，本机可以加上 `--model .\pose_landmarker_lite.task` 切回已下载的轻量模型。 [MediaPipe 模型说明](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker#models)

## 把实时动作送入 VRChat

在 PCVR 的 VRChat 中启用 OSC。双击 `启动电脑摄像头动捕.cmd`，输入自己的真实身高（厘米），即可用默认实体摄像头开始动捕。也可以在此目录的 PowerShell 里运行下面的命令，指定这台电脑当前的实体摄像头 `1`。

```powershell
$vrcHeightCm = Read-Host '请输入你的真实身高（厘米）'
.\.venv\Scripts\python.exe preview.py --camera 1 --osc --height-cm $vrcHeightCm
```

1. 戴好头显，点一下预览窗口并按 **C**。在 **5 秒**倒计时内到站位。最后一秒正对镜头站直，双脚自然分开、前后齐平，让头显、双肩和两只鞋完整入镜。程序分别记下腰和两踝相对头部的站姿深度，把这个站姿作为三个点共同的前后基准。若提示 `Step back`，稍微后退或调整镜头，头脚入镜后会继续校准。
2. 出现 **OSC: Sending 3/3** 后，在 VRChat 的 **OSC Debug** 里可以看到位置数值。抬脚时，对应脚的 `position` 应变化。要启用迈步深度，在进入第 3 步前先做下文的 **D** 校准，然后收脚站直。
3. 在 VRChat 的快捷菜单执行 **Calibrate FBT**，核对三个追踪球分别在腰和两个脚踝附近。如果球整体在角色前面，点一下电脑动捕预览并按 **B** 往后移。如果球整体在角色后面，按 **F** 往前移。每按一次移动 **2 厘米**，**0** 清除微调，按 **C** 重新对准也会清零。对齐后，回到游戏站直平视，同时按下左右手柄的扳机确认。 [VRChat FBT 校准](https://docs.vrchat.com/docs/full-body-tracking#using-full-body-tracking-in-vrchat)

### 用电脑摄像头校准迈步深度

1. 摄像头固定在脚踝上方，正对站位，画面下方给前迈的脚留一点空间。做完 **C** 的站姿校准后，记住右脚在地板上的位置。
2. 在动捕预览窗口按 **D**。在 **5 秒**内把右脚放回原脚印，左脚朝镜头迈约 **30 厘米**，两脚踩平，最后一秒保持这个姿势。可用一张 A4 纸的长边估步长。看到 **Floor depth ready** 就把左脚收回，再站直确认游戏里的 **Calibrate FBT**。若显示 `retry`，让双踝和脚跟入镜，再按 **D** 重试。
3. 分别用左脚、右脚向前迈，再回到并排站姿。预览里的 **L-R** 是发给游戏的两脚前后差，正数表示左脚在前，负数表示右脚在前。迈步校准用的是原站位附近的地面透视，厘米值是估算。移过摄像头或换了站位时，重新做 **C**、**D**。

双脚踩地时，程序会用脚踝和脚跟在画面里的位移修正迈步深度。抬脚或脚跟被挡时，会逐渐交回人体模型估算。弯腰时，程序还会核对躯干在画面里是否缩短、肩宽相对髋宽是否随前倾变化，再调整腰脚相对头部的前后位置。

校准后，双击 `查询脚部追踪.cmd` 查看游戏当前的 `TrackingType`。用本项目时，`6` 表示游戏用上了双脚。如果本轮游戏记录了详细的校准日志，窗口还会按本程序的编号列出最近一次校准采用的输入点，以及漏掉了哪只脚。 [VRChat 追踪状态说明](https://docs.vrchat.com/docs/vrchat-202221#features) · [VRChat OSCQuery 说明](https://docs.vrchat.com/docs/oscquery)

OSC 行里的 `Held` 表示程序暂时沿用某个追踪点最近的坐标，最多 0.25 秒。追踪点在 0.8 秒内重新出现时会平滑接回。`Head est.` 表示耳部可见度不足，程序用肩部和站姿校准结果估计头部参考。

该模式把单摄像头估计的腰和双脚位置送给 VRChat，头部参考点用于对齐头显。填写身高后，程序把站姿时双耳中点到脚踝的距离缩放到身高的约 90%。弯腰时用肩部相对腰部的方向估计腰部前倾。侧倾时，程序比较左右髋的高低和校准时的站姿。可以双脚踩地，先只歪上身，再轻轻提起一侧胯骨，观察镜中角色的腰能否做出这两种动作。 [VRChat OSC 接口](https://docs.vrchat.com/docs/osc-trackers#receiving-head-data)

正面校准时，程序把腰和双脚中点对齐到头部正下方，并记住自然脚距。站稳或只抬手时，程序用画面里的双肩、髋和两踝核对站姿，减弱虚拟腰腿一起滑动、脚尖抖动的现象。头显出画时也能用这个站姿参考。试效果时可以先站稳几秒，再只抬手，最后侧倾或抬起一只脚，观察镜中的区别。

双脚踩地、上身侧倾时，程序会用画面里的脚踝间距修正两脚意外并拢或分开的现象。明显侧倾、下蹲或抬脚时，会逐渐恢复动作幅度。只有几厘米且正对镜头的前后移动仍可能显得偏小。

程序会记住双脚并排站立时的高度差和鞋尖方向。一只脚抬起或向前迈，两侧脚踝的高低差越明显，程序就越信任模型估计的前后距离。脚跟和前脚掌也用来核对脚尖的抬落和转向。脚尖接近竖直时，水平朝向暂时沿用最近的角度。 [MediaPipe 足部关键点](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker#pose_landmarker_model)

## 测试 VRChat 是否收到坐标

在 PC 上以 VR 模式进入 VRChat，打开动作菜单里的 **OSC → OSC Debug**。在此目录的 PowerShell 里运行以下命令。 [VRChat OSC Debug 说明](https://docs.vrchat.com/docs/osc-debugging)

```powershell
python osc_test.py
```

脚本向本机的 VRChat 默认端口 `9000` 发送约 20 秒固定坐标。看到 `/tracking/trackers/1/position`、`/tracking/trackers/2/position` 和 `/tracking/trackers/3/position` 就说明游戏收到了测试点。用上面的实时模式校准和试动作。 [VRChat OSC 端口说明](https://docs.vrchat.com/docs/osc-overview#vrchat-ports)

MediaPipe 在本机处理画面。Google 说明 SDK 会发送 API 性能和使用指标。 [MediaPipe 隐私说明](https://developers.google.com/edge/mediapipe/solutions/privacy)

这个练习借鉴了单摄像头加 MediaPipe 的实现路线。关键点编号和模型来自 Google 的 Pose Landmarker。 [开源参考](https://github.com/ju1ce/Mediapipe-VR-Fullbody-Tracking) · [MediaPipe 文档](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)
