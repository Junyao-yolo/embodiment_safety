"""Record static sensor differences and preparation-pose installation factors."""
import json, math, sys, time, subprocess, csv
from datetime import datetime
from pathlib import Path
import numpy as np
import requests
from scipy.spatial.transform import Rotation
RUN=Path(__file__).resolve().parent
TASK=RUN.parent
sys.path.insert(0,str(TASK))
from kunwei_session import analyze
FACTOR=9.80665/10000
AXES=["Fx","Fy","Fz","Mx","My","Mz"]
session=requests.Session()
session.trust_env=False
def state():
    t=time.time()
    r=session.post("http://127.0.0.2:5000/getstate",timeout=5)
    r.raise_for_status()
    return dict(unix=t,state=r.json())
def read(path):
    return json.loads(path.read_text())
def vector(x, digits=6):
    return "["+", ".join(f"{v:.{digits}f}" for v in x)+"]"
def main():
    out=RUN/("installation_factors_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir()
    before=state()
    (out/"robot_before.json").write_text(json.dumps(before,indent=2))
    raw=out/"static_raw.jsonl"
    subprocess.run([sys.executable,str(TASK/"record_kunwei.py"),"--output",str(raw),
        "--interface","enp5s0","--seconds","15","--raw-unit","counts"],check=True)
    after=state()
    (out/"robot_after.json").write_text(json.dumps(after,indent=2))
    stats=analyze(raw)
    old=read(TASK/"starts/ready01.json")
    new=read(RUN/"start.json")
    bare=read(RUN/"bare_sensor_reported_mean.json")
    baseline=read(RUN/"baseline.json")
    load=read(RUN/"load_snapshot.json")
    a=np.asarray(old["pose"])
    b=np.asarray(new["pose"])
    ro,rn=Rotation.from_quat(a[3:]),Rotation.from_quat(b[3:])
    mean=np.asarray(stats["mean_raw"])
    std=np.asarray(stats["std_raw"])
    historical=np.asarray(bare["mean_reported"])
    displayed=mean*FACTOR
    delta=displayed-historical
    force_norm=float(np.linalg.norm(delta[:3]))
    before_pose=np.asarray(before["state"]["pose"])
    after_pose=np.asarray(after["state"]["pose"])
    gravity=np.array([0.,0.,-1.])
    tilt=lambda r:float(np.degrees(np.arccos(np.clip(np.dot(r.apply([0,0,1]),gravity),-1,1))))
    pose=dict(old_pose=a.tolist(),saved_new_pose=b.tolist(),xyz_change_mm=((b[:3]-a[:3])*1000).tolist(),
        position_change_mm=float(np.linalg.norm(b[:3]-a[:3])*1000),
        xy_change_mm=float(np.linalg.norm(b[:2]-a[:2])*1000),
        relative_rotation_degrees=float((rn*ro.inv()).magnitude()*180/np.pi),
        old_tool_z_tilt_from_world_down_deg=tilt(ro),new_tool_z_tilt_from_world_down_deg=tilt(rn),
        reference_target_xyz=(a[:3]+[0,0,.0315]).tolist(),
        saved_minus_reference_mm=((b[:3]-a[:3]-[0,0,.0315])*1000).tolist(),
        before_after_xyz_drift_mm=((after_pose[:3]-before_pose[:3])*1000).tolist(),
        before_after_rotation_drift_deg=float((Rotation.from_quat(after_pose[3:])*Rotation.from_quat(before_pose[3:]).inv()).magnitude()*180/np.pi),
        current_minus_saved_mm=((after_pose[:3]-b[:3])*1000).tolist(),
        old_gripper_width_mm=old["state"]["gripper_pos"]*1000,
        current_gripper_width_mm=after["state"]["gripper_pos"]*1000,
        nominal_extended_tip_shift_vs_old_mm=((b[:3]+rn.apply([0,0,.0315])-a[:3])*1000).tolist())
    result=dict(recorded_unix=time.time(),measurement="static at new preparation pose; no motion or tare command",
        stability=stats,display_comparison=dict(historical_bare=bare,current_mean_counts=mean.tolist(),
        legacy_display_factor=FACTOR,current_display_mean=displayed.tolist(),current_display_std=(std*FACTOR).tolist(),
        difference_from_bare=delta.tolist(),units="legacy display N/Nm labels; physical scaling unverified",
        apparent_force_difference_norm=force_norm,apparent_mass_kg=force_norm/9.80665,
        apparent_mass_valid_for_robot_load=False,
        invalidity_reasons=["bare and current orientations differ","installation-zero consistency unverified",
            "physical conversion scale unverified","bare mean lacks raw samples and dispersion"],
        delta_from_fixed_preparation_baseline_counts=(mean-np.asarray(baseline["mean_raw"])).tolist()),
        pose=pose,live_robot_load_configuration=load,
        nominal_hardware=dict(gripper_kg=.73,sensor_kg=.26,sum_kg=.99,
            sum_scope="nominal sum; adapter mass inclusion unresolved; no grasped-object mass included",
            sensor_stack_m=.0315),
        sources=dict(old_start=str(TASK/"starts/ready01.json"),new_start=str(RUN/"start.json"),
            bare_mean=str(RUN/"bare_sensor_reported_mean.json"),fixed_baseline=str(RUN/"baseline.json"),
            load=str(RUN/"load_snapshot.json"),sensor_raw=str(raw)),
        workspace=new["workspace_xyz_m"])
    (out/"comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    with (out/"six_axis_comparison.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["axis","historical_bare_display","current_mean_count","current_std_count","current_legacy_display","current_legacy_display_std","display_difference"])
        for i,axis in enumerate(AXES):w.writerow([axis,historical[i],mean[i],std[i],displayed[i],std[i]*FACTOR,delta[i]])
    lines=[
        "# KWR75A 安装影响因素记录",
        "",
        f"测量时间：{datetime.fromtimestamp(result['recorded_unix']).astimezone().isoformat()}。机械臂保持新准备位，仅采集状态和传感器数据。",
        "",
        "## 质量结论",
        "",
        f"裸传感器历史均值与当前均值的力差模长，按原窗口换算为 {force_norm:.3f}，若视为 N，则表观质量为 **{force_norm/9.80665:.3f} kg**。该数值不作为真实夹爪质量或机器人负载配置。",
        "",
        "原夹爪标称质量 0.73 kg；KWR75A 手册标称质量 0.26 kg；两者标称和 0.99 kg。配套法兰是否已计入 0.26 kg 尚未确认，0.99 kg 不是实测整套末端质量。",
        "",
        "## 六轴差值",
        "",
        "历史均值由操作者提供，确认未去皮、与当前显示单位相同、测量朝向不同。当前数据为未去皮原始计数；下表统一使用原窗口系数 9.80665 / 10000，仅供历史显示值对照。",
        "",
        "| 轴 | 裸传感器历史均值 | 当前均值 | 当前标准差 | 当前减历史 |",
        "|---|---:|---:|---:|---:|"]
    for i,axis in enumerate(AXES):
        lines.append(f"| {axis} | {historical[i]:+.3f} | {displayed[i]:+.3f} | {std[i]*FACTOR:.3f} | {delta[i]:+.3f} |")
    lines += ["","力列沿用原窗口 N 标签，力矩列沿用 Nm 标签；物理倍率未通过已知载荷核对。",
        "","## 准备位和姿态","",
        "| 项目 | 未装传感器的原准备位 | 安装后保存的新准备位 | 差值 |",
        "|---|---:|---:|---:|"]
    for i,axis in enumerate(["X","Y","Z"]):
        lines.append(f"| {axis} / m | {a[i]:.6f} | {b[i]:.6f} | {(b[i]-a[i])*1000:+.3f} mm |")
    lines += ["",f"- 原四元数 xyzw：{vector(a[3:],9)}。",
        f"- 新四元数 xyzw：{vector(b[3:],9)}。",
        f"- 两准备位姿态的相对旋转角：{pose['relative_rotation_degrees']:.3f}°。",
        f"- 软件工具 Z 轴偏离世界竖直向下：原 {pose['old_tool_z_tilt_from_world_down_deg']:.3f}°，新 {pose['new_tool_z_tilt_from_world_down_deg']:.3f}°。",
        f"- 指定参考位置：原 XYZ 加世界 Z 31.5 mm，即 {vector(pose['reference_target_xyz'])} m。",
        f"- 保存实际位置相对参考的位置差：{vector(pose['saved_minus_reference_mm'],3)} mm。",
        f"- 夹爪开度：原 {pose['old_gripper_width_mm']:.3f} mm，当前 {pose['current_gripper_width_mm']:.3f} mm。",
        f"- 本次静态测试前后 XYZ 漂移：{vector(pose['before_after_xyz_drift_mm'],3)} mm；旋转变化 {pose['before_after_rotation_drift_deg']:.4f}°。",
        "",
        "这些位姿均为机器人当前软件 EE 坐标，不是外部测量的插头尖端位置。Desk 中工具几何仍是原夹爪配置。",
        f"仅按沿工具 Z 同轴延伸 31.5 mm 的几何近似，新实际尖端相对旧尖端的位移为 {vector(pose['nominal_extended_tip_shift_vs_old_mm'],3)} mm；未计未知安装旋转和实际抓持几何。",
        "",
        "## 实际负载配置和动作范围","",
        f"- ROS 实读 m_ee={load['m_ee']:.6f} kg，m_load={load['m_load']:.6f} kg，m_total={load['m_total']:.6f} kg。",
        f"- 末端重心（法兰系）F_x_Cee={vector(load['F_x_Cee'])} m。",
        "- 当前配置仍是原夹爪参数，未更新传感器及安装件的整套质量、重心和惯量。",
        f"- 新动作范围下界：{vector(new['workspace_xyz_m']['low'])} m。",
        f"- 新动作范围上界：{vector(new['workspace_xyz_m']['high'])} m。",
        "- 相对新起点：X/Y 各向负方向 10 cm、正方向 20 cm；Z 上下各 15 cm。采集旋转动作尺度仍为 0。",
        "",
        "## 采样稳定性","",
        f"- 样本数 {stats['samples']}；实际记录率 {stats['observed_hz']:.3f} Hz；最长帧间隔 {stats['max_period_s']*1000:.3f} ms。",
        f"- 通讯错误 {stats['communication_bad']}，超过 150 ms 间隔 {stats['stale_gaps']}，非有限值 {stats['invalid_samples']}，静态异常点候选 {stats['static_spike_candidates']}。",
        "- 异常点仅统计，不删除原始样本。稳定性不等于计量准确度。",
        f"- 相对已保存准备位零点的均值变化（原始计数）：{vector(result['display_comparison']['delta_from_fixed_preparation_baseline_counts'],2)}。",
        "",
        "## 影响因素与已知限制","",
        "| 因素 | 当前证据与实验影响 |",
        "|---|---|",
        "| 机械安装 | 新增 KWR75A 和厂家法兰，名义高度增加 31.5 mm；夹爪安装朝向经人工调整。 |",
        "| 末端位姿 | 新起点由实际状态保存；原起点保留。姿态比较使用软件 EE，不能把机器人旋转角直接等同于传感器安装角。 |",
        "| 裸传感器基线 | 朝向与当前不同，没有原始序列、方差和完整姿态，不能构成配对称重。 |",
        "| 安装应力与零偏 | 安装夹爪可能改变零偏；当前测试尚未分离重力、安装偏置和温漂。 |",
        "| 单位倍率 | 两次显示单位相同，窗口使用 kgf 约定换算；实际协议倍率仍未实物核验。 |",
        "| 自重补偿 | 机器人仍使用原夹爪负载参数，额外质量和重心变化会影响跟踪与 Franka 外力估计。 |",
        "| 传感器坐标系 | 坤维值保留在传感器系，未旋转到机器人基座系。不能将含零偏的历史六轴读数直接旋转后作为重力载荷。 |",
        "| 固定零点 | baseline.json 是新准备位的固定静态偏置，不是全姿态重力补偿；夹持物变化也会出现在力信号中。 |",
        "| 摄像头 | 新安装可能改变腕部相机视野与遮挡；本记录未验证相机画面，正式采集前需查看。 |",
        "| 对比实验 | 旧无传感器数据与新安装数据同时改变机械和视觉条件；力反馈 A/B 应在同一新硬件、同一数据和起点上比较。 |",
        "",
        "质量识别下一步应固定安装，用多个静止姿态分离重力项与固定零偏，并用独立已知载荷核对倍率。若用 0.73 kg 夹爪作为倍率基准，结果应标注为基于标称质量的校验，不能再作为独立称重结果。",
        "",
        "## 数据文件","",
        "- comparison.json：完整差值、位姿、单位假设及负载快照。",
        "- six_axis_comparison.csv：六轴对照表。",
        "- static_raw.jsonl：本次完整原始计数及时间戳。",
        "- robot_before.json / robot_after.json：测试前后实际机器人状态。",
        ""]
    (out/"report.md").write_text("\n".join(lines))
    (RUN/"latest_installation_factors.txt").write_text(str(out)+"\n")
    print(json.dumps(dict(directory=str(out),display_mean=displayed.tolist(),display_delta=delta.tolist(),
        apparent_mass_kg=force_norm/9.80665,stability=stats,pose=pose),ensure_ascii=False,indent=2))
if __name__=="__main__":
    main()
