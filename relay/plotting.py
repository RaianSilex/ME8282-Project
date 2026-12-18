import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

from .config import MODE_LABELS


MODE_COLORS = {"fixed": "#b05022", "lmi": "#086a76", "true": "#46275c"}
GATE_COLORS = {"load": "#bfe5ee", "unload": "#f5cfaa"}
TRANSFER_COLORS = {"load": "#266db0", "unload": "#b75a16"}
CASE_LABELS = {
    "nominal": "Nominal", "heavy_payload": "50% payload", "fast_transfer": "Faster transfer",
    "accel_bias": "Accel. bias", "thrust_scale": "Thrust scale", "slow_motors": "Slower motors",
}
STYLE = {
    "font.size": 11, "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"],
    "mathtext.fontset": "stix", "svg.fonttype":"path", "svg.hashsalt":"me8282", "pdf.fonttype":42,
    "axes.titlesize":11, "axes.labelcolor": "#202b37", "axes.titlecolor": "#202b37",
    "axes.edgecolor": "#adb8c4", "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#dce4ed", "grid.linewidth": 0.7, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
}


def _shade(ax, period, cycles, transfer):
    for i in range(cycles):
        for kind, (a, b) in transfer.items():
            ax.axvspan(i*period+a, i*period+b, color=GATE_COLORS[kind], alpha=0.50, lw=0, zorder=0)


def _time_axes(ax, period, cycles, transfer, view):
    _shade(ax, period, cycles, transfer)
    ax.set_xlim(*view)
    ax.grid(True, zorder=0)


def _plot_route(ax, log, mask, mode):
    route = log["desired_position"][mask]
    states = log["state"][mask, :3]
    ax.plot(*route.T, color="#66788c", lw=2.1, ls="--", label="Reference path")
    ax.plot(*states.T, color=MODE_COLORS[mode], lw=1.5, label="Actual path")
    for j, (kind, label) in enumerate((("load", "Pickup"), ("unload", "Drop-off"))):
        segment = np.where(log["gates"][mask, j, None], states, np.nan)
        ax.plot(*segment.T, color=TRANSFER_COLORS[kind], lw=3.5, label=label)
    altitude = np.r_[route[:, 2], states[:, 2]]
    ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.labelpad = 10
        axis.set_major_locator(MaxNLocator(5))
    ax.set_zlim(altitude.min()-2, altitude.max()+2)
    ax.set_box_aspect((1.6, 1.0, 0.50))
    ax.view_init(elev=24, azim=-63)


def _export(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".svg", ".pdf"):
        fig.savefig(path.with_suffix(ext), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def _axes(ax):
    ax.set_axisbelow(True)
    ax.grid(True)
    ax.tick_params(length=3, color="#a4aab1")


def _window(ax, bounds):
    for j,(a,b) in enumerate(bounds):
        ax.axvspan(a,b,fc=("#dceef6","#fce5cf")[j],lw=0,zorder=-2)


def _legend(fig, handles, n, y=1.0):
    fig.legend(handles=handles, ncol=n, loc="lower center", bbox_to_anchor=(0.5,y),
               columnspacing=1.35, handletextpad=0.5, borderaxespad=0, handlelength=2.1)


def _route(log, out, period, t0):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.02))
    fig.subplots_adjust(left=0.105, right=0.975, top=0.94, bottom=0.30, wspace=0.38)
    ids = np.flatnonzero((log["time"] >= t0) & (log["time"] <= t0+period))
    phase = log["time"][ids]-t0
    x, y, z = log["state"][ids,:3].T
    for a, h, v in ((axes[0],x,y),(axes[1],phase,z)):
        _axes(a)
        a.plot(h,v,color="#3b4961",lw=1.6)
        for j, label in enumerate(("Pickup","Drop-off")):
            ix = np.flatnonzero(log["gates"][ids,j])
            ix = ix[ix<len(ids)-1]
            if len(ix):
                ix = np.r_[ix, ix[-1]+1]
                a.plot(h[ix],v[ix],lw=3.3,color=("#147496","#ba501f")[j],label=label)
    axes[0].set(xlabel="x (m)",ylabel="y (m)",xticks=[0,30,60,90,120],yticks=[-30,0,30],ylim=(-35,35))
    axes[0].plot(x[0],y[0],"o",color="#18273a",ms=4.5)
    axes[0].annotate("Start",(x[0],y[0]),xytext=(7,-5),textcoords="offset points")
    axes[1].set(xlabel="Cycle time (s)",ylabel="z (m)",xticks=[0,30,60,90,120],yticks=[20,24,28],ylim=(18,30))
    _legend(fig,axes[1].get_legend_handles_labels()[0],2,0.95)
    _export(fig,out/"01_route")


def _error_plot(logs, out, period, t0, windows):
    fig, axes = plt.subplots(3,2,figsize=(6.5,3.94),sharex="col",gridspec_kw={"width_ratios":[1,2.55]})
    fig.subplots_adjust(left=0.12,right=0.975,bottom=0.145,top=0.918,wspace=0.26,hspace=0.27)
    t = logs["lmi"]["time"]
    for col,(begin,end,title) in enumerate(((0,4,"First 4 s"),(t0,t0+period,f"Cycle {round(t0/period)+1}"))):
        ids = np.flatnonzero((t>=begin)&(t<=end))
        axes[0,col].set_title(title,loc="left",fontsize=11)
        for i,ax in enumerate(axes[:,col]):
            _axes(ax)
            if col:
                _window(ax,[(a+begin,b+begin) for a,b in windows])
            for mode,ls,lw in zip(MODE_LABELS,["-","-",(0,(3,3))],[1.55,1.7,0.95]):
                log = logs[mode]
                err = log["state"][ids,i]-log["desired_position"][ids,i]
                ax.plot(t[ids],err,lw=lw,ls=ls,color=MODE_COLORS[mode],label=MODE_LABELS[mode])
            ax.set_xlim(begin,end)
            if col==0:
                ax.set_ylabel(f"$e_{'xyz'[i]}$ (m)")
                ax.set_xticks([0,2,4])
            else:
                ax.set_xticks(np.linspace(begin,end,7))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3,min_n_ticks=2))
            ax.margins(y=0.12)
        axes[-1,col].set_xlabel("Time (s)")
    _legend(fig,axes[0,0].get_legend_handles_labels()[0],3,0.99)
    _export(fig,out/"02_position_error")


def _mass_plot(log, out, t0, windows):
    fig, axes = plt.subplots(2,1,figsize=(6.5,3.42),sharex=True)
    fig.subplots_adjust(left=0.135,right=0.978,top=0.962,bottom=0.17,hspace=0.17)
    t = log["time"]
    start = max(0,t0-4)
    end = t0+windows[1][1]+11
    ids = (t>=start)&(t<=end)
    for j,(ax,truth,label) in enumerate(zip(axes,(log["state"][:,12],log["flow"]),("Mass (kg)","Flow (kg/s)"))):
        _axes(ax)
        _window(ax,[(a+t0,b+t0) for a,b in windows])
        ax.plot(t[ids],truth[ids],color="#223347",lw=1.8,label="True")
        ax.plot(t[ids],log["zhat"][ids,j],color="#047e7b",ls=(0,(5,1.5)),lw=1.35 if j==0 else 0.85,label="Estimated")
        ax.set_xlim(start,end)
        ax.set_ylabel(label)
        ax.margins(y=0.17)
    axes[0].set_yticks([2,2.3,2.6])
    axes[1].set_yticks([-0.08,0,0.08])
    axes[1].set_xlabel("Time (s)")
    _legend(fig,axes[0].get_legend_handles_labels()[0]+[Patch(facecolor=c,label=s) for c,s in zip(["#dceef6","#fce5cf"],["Pickup","Drop-off"])],4,0.97)
    _export(fig,out/"03_mass_and_flow")


def _actuation(log,slow,out):
    fig, axes = plt.subplots(1,2,figsize=(6.5,2.20))
    fig.subplots_adjust(left=0.1,right=0.978,bottom=0.26,top=0.96,wspace=0.36)
    for ax in axes:
        _axes(ax)
        ax.set(xlabel="Time (s)",xlim=(0,2),xticks=[0,0.5,1,1.5,2])
    for case,lab,c in [(log,"45 ms","#087674"),(slow,"150 ms","#b95426")]:
        ids = case["time"]<=2
        time = case["time"][ids]
        tilt = np.degrees(np.arccos(np.clip(case["body_z"][ids,2],-1,1)))
        axes[0].plot(time,tilt,color=c,lw=1.45,label=lab)
        axes[1].plot(time,case["rotor_command"][ids].min(axis=1),color=c,lw=1.2,label=lab)
    axes[0].set(ylabel="Tilt (deg)",ylim=(0,15),yticks=[0,5,10,15])
    axes[1].set(ylabel="Min. command (rad/s)",ylim=(-15,435),yticks=[0,100,200,300,400])
    axes[1].axhline(0,ls="--",color="#41495b",lw=1)
    _legend(fig,axes[0].get_legend_handles_labels()[0],2,0.97)
    _export(fig,out/"04_motor_lag")


def _diagram(out):
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(6.5,1.98))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,650),ylim=(0,198))
    ax.set_axis_off()
    ink,teal = "#233854","#006761"
    def box(x,y,w,h,label,feedback=False):
        col = teal if feedback else ink
        ax.add_patch(Rectangle((x,y),w,h,fc="#e6f5ef" if feedback else "#f1f5f9",ec=col,lw=0.9))
        ax.text(x+w/2,y+h/2,label,color=col,ha="center",va="center",linespacing=1.12)
    def path(xy, col=ink):
        if len(xy)>2:
            ax.plot(*zip(*xy[:-1]),lw=1,color=col)
        ax.annotate("",xy=xy[-1],xytext=xy[-2],arrowprops=dict(arrowstyle="-|>",color=col,lw=1,shrinkA=0,shrinkB=0))
    box(6,102,85,49,"Route")
    box(116,102,118,49,"Position\ncontrol")
    box(261,102,123,49,"Attitude\ncontrol")
    box(412,102,107,49,"Rotor\nallocation")
    box(546,102,99,49,"Motors\nand body")
    for x,y in [(91,116),(234,261),(384,412),(519,546)]:
        path([(x,126),(y,126)])
    box(273,9,171,43,"Mass and flow\nobserver",True)
    path([(596,102),(596,30),(444,30)],teal)
    path([(273,30),(175,30),(175,102)],teal)
    ax.text(518,36,"Rotor speed,\nspecific force",ha="center",color=teal)
    ax.text(222,38,"Est. mass",ha="center",color=teal)
    path([(565,151),(565,180),(195,180),(195,151)])
    path([(322,180),(322,151)])
    ax.plot(322,180,"o",color=ink,ms=3)
    ax.text(441,183,"Motion feedback",va="bottom",ha="center",color=ink)
    path([(621,174),(621,151)])
    ax.text(621,179,"Flow",ha="center",color=ink)
    path([(220,102),(220,76),(460,76),(460,102)])
    ax.text(340,79,"Collective thrust",va="bottom",ha="center",color=ink)
    _export(fig,out/"06_controller")


@plt.rc_context(STYLE)
def comparison_plots(logs, info, out):
    from .evaluation import load_log
    period = info["route"]["period"]
    t0 = period if info["run"]["cycles"]>=2 else 0
    trans = info["scenario"]["transfer"]
    windows = (trans["load"],trans["unload"])
    from .spatial import spatial_plots
    spatial_plots(logs, out, t0, period, windows, MODE_COLORS, _export)
    _route(logs["lmi"],out,period,t0)
    _error_plot(logs,out,period,t0,windows)
    _mass_plot(logs["lmi"],out,t0,windows)
    _diagram(out)
    slow = out/"logs"/"slow_motors"/"lmi.npz"
    if slow.exists():
        other, meta = load_log(slow)
        if meta["run"] == info["run"]:
            _actuation(logs["lmi"],other,out)


@plt.rc_context(STYLE)
def sensitivity_plot(summaries, out):
    rows = [r for r in summaries if r["phase"]=="all"]
    names = list(dict.fromkeys(r["scenario"] for r in rows))
    values = {(r["scenario"],r["mode"]):float(r["position_3d_rms_m"]) for r in rows}
    fig, ax = plt.subplots(figsize=(6.5,2.50))
    fig.subplots_adjust(bottom=0.23,left=0.216,right=0.977,top=0.985)
    ax.set_axisbelow(True)
    ax.grid(axis="x")
    y = np.arange(len(names))
    for i, (mode,name) in enumerate(MODE_LABELS.items()):
        pos = y+(i-1)*0.235
        z = np.array([values[key,mode] for key in names])
        ax.barh(pos,z,height=0.215,color=MODE_COLORS[mode],label=name)
    ax.set_yticks(y,[CASE_LABELS[key] for key in names])
    ax.set_ylim(len(names)-0.5,-0.5)
    ax.set_xlim(0,max(0.60,1.04*max(values.values())))
    ax.set_xlabel("3D position RMS (m)")
    _legend(fig,ax.get_legend_handles_labels()[0],3,1)
    _export(fig,out/"05_sensitivity")


@plt.rc_context(STYLE)
def observer_plot(csv_path, out, transfer, period):
    with csv_path.open() as file:
        rows = list(csv.DictReader(file))
    cases = list(dict.fromkeys(row["case"] for row in rows))
    fig, axes = plt.subplots(len(cases), 2, figsize=(10.5, 8.1), layout="constrained")
    for i, name in enumerate(cases):
        data = [row for row in rows if row["case"] == name]
        col = lambda key: np.array([float(row[key]) for row in data])
        t = col("time_s")
        for ax, variable, unit in zip(axes[i], ("mass", "flow"), ("kg", "kg_s")):
            ax.plot(t, col(f"{variable}_{unit}"), color="#253449", lw=1.8, label="True")
            ax.plot(t, col(f"estimated_{variable}_{unit}"), color=MODE_COLORS["lmi"],
                    lw=1.2, ls="--", label="Estimated")
            ax.grid(True)
            ax.set_xlim(0, t[-1])
            if name == "smooth_cycle":
                _shade(ax, period, 1, {"load": transfer.load, "unload": transfer.unload})
    axes[0, 0].set_title("Mass (kg)", loc="left")
    axes[0, 1].set_title("Flow (kg/s)", loc="left")
    for row, name in zip(axes, cases):
        row[0].set_ylabel(name.replace("_", " ").capitalize())
    axes[0, 1].legend(loc="best", ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    fig.suptitle("Standalone observer verification · exact thrust and specific force", weight="bold")
    _export(fig, out)


@plt.rc_context(STYLE)
def replay_gif(log, info, path, cycle):
    if not 1 <= cycle <= info["run"]["cycles"]:
        raise ValueError(f"Cycle must be 1–{info['run']['cycles']} for this log.")
    period = info["route"]["period"]
    start, end = (cycle-1)*period, cycle*period
    t = log["time"]
    route_mask = (t >= start) & (t < end)
    indices = np.flatnonzero(route_mask)
    frames = indices[np.linspace(0, len(indices)-1, 120, dtype=int)]
    fig = plt.figure(figsize=(7.4, 5.5), layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=(4.5, 1))
    ax = fig.add_subplot(grid[0], projection="3d")
    _plot_route(ax, log, route_mask, info["mode"])
    vehicle, = ax.plot([], [], [], marker="o", ms=9, color="#182736", mec="white", mew=0.9, ls="")
    ax.legend(loc="lower center", bbox_to_anchor=(0.49, -0.11), ncol=4, fontsize=8)
    title = fig.suptitle("", weight="bold")
    timeline = fig.add_subplot(grid[1])
    cycle_time = t[route_mask] - start
    timeline.plot(cycle_time, log["state"][route_mask, 12], color="#253449", lw=1.6)
    transfer = info["scenario"]["transfer"]
    _time_axes(timeline, period, 1, {"load": transfer["load"], "unload": transfer["unload"]}, (0, period))
    cursor = timeline.axvline(0, color=MODE_COLORS[info["mode"]], lw=1.4)
    timeline.set(ylabel="Mass (kg)", xlabel="Cycle time (s)")
    timeline.yaxis.set_major_locator(MaxNLocator(3))

    def draw(k):
        vehicle.set_data_3d(*log["state"][k:k+1, :3].T)
        elapsed = t[k] - start
        load, unload = log["gates"][k]
        if load:
            phase = "Loading"
        elif unload:
            phase = "Unloading"
        elif elapsed < transfer["load"][0]:
            phase = "Approach"
        elif elapsed < transfer["unload"][0]:
            phase = "Carrying"
        else:
            phase = "Returning"
        cursor.set_xdata([elapsed, elapsed])
        title.set_text(f"Cycle {cycle}  ·  {elapsed:05.1f} s  ·  {phase}")

    path.parent.mkdir(parents=True, exist_ok=True)
    animation = FuncAnimation(fig, draw, frames=frames, blit=False)
    animation.save(path, writer=PillowWriter(fps=12), dpi=90)
    plt.close(fig)
