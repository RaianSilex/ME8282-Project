import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import matplotlib.pyplot as plt


def _frame(zticks, ztitle, suffix=""):
    low, high = zticks[0], zticks[-1]
    angle, elevation = np.deg2rad([19, 21])
    s, c = np.sin(angle), np.cos(angle)
    ink, axis, grid = "#23374c", "#8498a9", "#d7e0e7"
    fig = plt.figure(figsize=(6.75, 3.44))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(-247, 239), ylim=(-27, 220.68), aspect="equal")
    ax.set_axis_off()

    def project(x, y, z):
        u, v = 3.04 * (60 - np.asarray(x)), -3.04 * np.asarray(y)
        h = (np.asarray(z) - low) * (86 / (high - low))
        return np.broadcast_arrays(c * u + s * v, np.sin(elevation) * (c * v - s * u) + h + 52.5)

    def edge(a, b, color=grid, width=0.52, style="-", layer=1):
        q = np.array([a, b])
        ax.plot(*project(*q.T), color=color, lw=width, ls=style, zorder=layer)

    def face(xyz, color):
        xy = np.array(project(*np.array(xyz).T)).T
        ax.add_patch(Polygon(xy, facecolor=color, edgecolor="none", zorder=0))

    def text(xyz, offset, value, **kw):
        x, y = project(*xyz)
        ax.text(x+offset[0], y+offset[1], value, ha="center", va="center", color=ink, **kw)

    face([(120,30,low),(0,30,low),(0,-30,low),(120,-30,low)], "#f5f8fa")
    face([(120,30,low),(120,-30,low),(120,-30,high),(120,30,high)], "#f9fbfd")
    face([(120,-30,low),(0,-30,low),(0,-30,high),(120,-30,high)], "#fafcfd")
    for x in range(0,121,30):
        edge((x,30,low),(x,-30,low))
        edge((x,-30,low),(x,-30,high))
        text((x,30,low),(-2,-10),str(x),fontsize=10)
    for y in [-30,0,30]:
        edge((0,y,low),(120,y,low))
        edge((120,y,low),(120,y,high))
        text((0,y,low),(13,-2),str(y).replace("-","−"),fontsize=10)
    for z in zticks:
        shade = "#a8b9ca" if z == 0 else grid
        edge((120,30,z),(120,-30,z),shade)
        edge((120,-30,z),(0,-30,z),shade)
        text((120,30,z),(-12,0),f"{z:g}".replace("-","−"),fontsize=10)
    edge((120,30,high),(120,30,low),axis,0.85)
    edge((120,30,low),(0,30,low),axis,0.85)
    edge((0,30,low),(0,-30,low),axis,0.85)
    text((60,30,low),(-2,-25),f"$x{suffix}$ (m)",fontsize=11)
    text((0,0,low),(26,-21),f"$y{suffix}$ (m)",fontsize=11)
    text((120,30,(low+high)/2),(-32,0),ztitle,rotation=90,fontsize=11)
    return fig, ax, project, edge


def _legend(ax, rows):
    handles = [Line2D([],[],color=color,lw=width,ls=style,label=name) for name,color,width,style in rows]
    ax.legend(handles=handles,ncol=len(rows),loc="upper center",bbox_to_anchor=(0.51,1.005),
              handletextpad=0.45,handlelength=2,columnspacing=1.2,borderaxespad=0,fontsize=11)


def _arrow(ax, xy, idx, color):
    delta = max(1,len(xy)//150)
    x,y = xy[idx]
    dx,dy = xy[idx+delta] - xy[idx-delta]
    length = np.hypot(dx,dy)
    if length <= 1e-9:
        return
    u,v = dx/length,dy/length
    p = np.array([[6,0],[-5,4.1],[-3.7,0],[-5,-4.1]])
    vertices = p @ np.array([[u,v],[-v,u]]) + [x,y]
    ax.add_patch(Polygon(vertices,fc=color,ec="none",zorder=8))


def spatial_plots(logs, out, start, period, windows, colors, export):
    log = logs["lmi"]
    time = log["time"]
    ids = np.flatnonzero((time>=start)&(time<=start+period))
    phase = time[ids]-start
    x,y,z = log["state"][ids,:3].T
    (a,b),(c,d) = windows
    fig,ax,project,edge = _frame([18,21,24,27,30],"$z$ (m)")
    ax.plot(*project(x,y,18),ls=(0,(3,2.5)),color="#9badbe",lw=0.95,zorder=2)
    for t in (a,b,c,d):
        i = np.argmin(np.abs(phase-t))
        edge((x[i],y[i],18),(x[i],y[i],z[i]),"#95a7ba",0.75,(0,(2.5,2)),3)
    traj = np.array(project(x,y,z)).T
    rows = [("Pickup","#147496",3.4,"-"),("Loaded","#223955",2.25,"-"),
            ("Drop-off","#ba501f",3.4,"-"),("Empty","#5b6880",1.9,(0,(5,2)))]
    for j,(t1,t2) in enumerate([(a,b),(b,c),(c,d),(d,period)]):
        path = traj[(phase>=t1)&(phase<=t2)]
        if len(path)<2:
            continue
        _,color,width,style = rows[j]
        ax.plot(*path.T,lw=width,color=color,ls=style,zorder=5,solid_capstyle="round")
        if j in [1,3]:
            _arrow(ax,path,len(path)//2,color)
    ax.plot(*traj[0],marker="o",ms=5.7,mec="white",mew=0.8,color="#17283f",zorder=9)
    ax.annotate("Start",xy=traj[0],xytext=(0,26),textcoords="offset points",
                color="#17283f",ha="center",fontsize=10.5,zorder=10,
                arrowprops=dict(arrowstyle="-",lw=0.7,color="#74889e",shrinkB=4))
    _legend(ax,rows)
    export(fig,out/"07_route_3d")
    u,v = log["desired_position"][ids,:2].T
    errors = {mode:100*(data["state"][ids,2]-data["desired_position"][ids,2]) for mode,data in logs.items()}
    top = int(15*np.ceil(max(abs(e).max() for e in errors.values())/15))
    top = max(30,top)
    fig,ax,project,edge = _frame([-top,-top/2,0,top/2,top],"$e_z$ (cm)","_d")
    for t in (a,b,c,d):
        i = np.argmin(np.abs(phase-t))
        edge((u[i],v[i],0),(u[i],v[i],errors["fixed"][i]),"#94a7bb",0.85,(0,(2,2)),3)
    rows = [("Fixed mass",colors["fixed"],1.95,"-"),("LMI observer",colors["lmi"],1.75,"-")]
    for j,mode in enumerate(["fixed","lmi"]):
        _,color,width,style = rows[j]
        xp,yp = project(u,v,errors[mode])
        ax.plot(xp,yp,lw=width+1.7,color="white",zorder=4+2*j)
        ax.plot(xp,yp,lw=width,ls=style,color=color,zorder=5+2*j)
    for t1,t2,name,offset in [(b,c,"Loaded leg",9),(d,period,"Empty return",23)]:
        mid = np.argmin(np.abs(phase-(t1+t2)/2))
        point = project(u[mid],v[mid],errors["fixed"][mid])
        ax.annotate(name,xy=point,xytext=(0,offset),textcoords="offset points",
                    ha="center",fontsize=10.5,color="#923f1a",zorder=9)
    _legend(ax,rows)
    export(fig,out/"08_vertical_error_3d")
