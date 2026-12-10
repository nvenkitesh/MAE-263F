% DRAW_PHYSICAL_SYSTEM  Free-body / schematic diagram of the planar DER solar array.
%   Shows geometry (stowed + deployed), nodes and DOFs, boundary conditions, stiffnesses,
%   lengths, masses, damping, hinge torques, bus reactions and the latch stop.
%   Parameters match solar_array_der/model.py (ArrayParams defaults).  Needs MATLAB R2016b+
%   (local functions at end of script).  Output: physical_system.png (300 dpi) and .pdf
clear; clc; close all;

%% ---------------- parameters (same as the Python code) ----------------
nPanels = 3;   Lp = 1.0;   Lh = 0.15;          % [m]
EAp = 1e4;     EAh = 5e2;                      % [N]
EIh = 547.68;                                  % [N m^2]  optimized design variable
rho = 0.5;     hScale = 0.05;                  % [kg/m], hinge density = hScale*rho
c   = 15;                                      % [N s/m] viscous damping per node
phiInit   = [0.35 -0.25];                      % [rad] stowed hinge fold angles
phiTarget = [0 0];                             % [rad] deployed (latched) angles

%% ---------------- geometry & stiffnesses ----------------
nEdges = 2*nPanels - 1;   nNodes = nEdges + 1;
isHinge = false(1,nEdges); isHinge(2:2:end) = true;
L0 = Lp*ones(1,nEdges);   L0(isHinge) = Lh;
EA = EAp*ones(1,nEdges);  EA(isHinge) = EAh;
K_seg = EA ./ L0;                              % [N/m] axial stiffness per segment
mSeg = rho*L0;            mSeg(isHinge) = rho*hScale*Lh;
mNode = zeros(1,nNodes);
for e = 1:nEdges
    mNode(e)   = mNode(e)   + 0.5*mSeg(e);
    mNode(e+1) = mNode(e+1) + 0.5*mSeg(e);
end
lBar = 0.5*(L0(1:end-1) + L0(2:end));          % Voronoi length at interior vertices
kTheta = EIh/(2*lBar(2));                      % equivalent hinge torsional stiffness

% turning angle at each interior vertex: half of each hinge fold on either side
turnStow = zeros(1,nNodes);
for h = 1:nPanels-1
    turnStow([2*h, 2*h+1]) = 0.5*phiInit(h);   % vertices 2h and 2h+1 (1-based) bound hinge h
end
xyS = zeros(nNodes,2);  xyD = zeros(nNodes,2);  th = 0;
xyS(2,:) = [L0(1) 0];   xyD(2,:) = [L0(1) 0];
for e = 2:nEdges
    th = th + turnStow(e);
    xyS(e+1,:) = xyS(e,:) + L0(e)*[cos(th) sin(th)];
    xyD(e+1,:) = xyD(e,:) + [L0(e) 0];
end

%% ---------------- figure ----------------
fig = figure('Color','w','Position',[50 50 1560 840]);
ax = axes('Position',[0.05 0.30 0.92 0.62]); hold(ax,'on'); axis(ax,'equal'); box(ax,'on');
xlim(ax,[-0.85 3.95]); ylim(ax,[-0.95 1.25]);
xlabel(ax,'x [m]'); ylabel(ax,'y [m]'); grid(ax,'on'); ax.GridAlpha = 0.15;
title(ax,'Planar DER model of a 3-panel solar array: free-body diagram (stowed configuration)', ...
      'FontSize',14);

% spacecraft bus (hatched wall) at x = 0
patch(ax,[-0.32 0 0 -0.32],[-0.90 -0.90 1.20 1.20],[0.85 0.85 0.9],'EdgeColor','k','LineWidth',1.2);
for yy = -0.84:0.14:1.12
    plot(ax,[-0.32 -0.14],[yy yy+0.12],'k-','LineWidth',0.5);
end
text(ax,-0.58,0.15,'SPACECRAFT BUS','Rotation',90,'FontWeight','bold','HorizontalAlignment','center');

% top-left note
text(ax,-0.80,1.15,'No gravity or external loads (orbit). Released from rest at t = 0.', ...
     'FontSize',9.5,'FontAngle','italic');

% top-right elastic force summary (E_s formula line removed)
text(ax,2.35,1.12,'F^{elastic} = -\partial E/\partial q,   E = E_s + E_b', ...
     'FontSize',10.5,'Color',[0.1 0.3 0.6],'FontWeight','bold');

% deployed (target) shape, dashed
yDeploy = -0.65;
plot(ax,xyD(:,1),xyD(:,2)+yDeploy,'--','Color',[0.2 0.6 0.3],'LineWidth',1.5);
plot(ax,xyD(:,1),xyD(:,2)+yDeploy,'s','Color',[0.2 0.6 0.3],'MarkerSize',5);
text(ax,1.65,yDeploy+0.11,'deployed / latched shape (\phi_{target} = 0)  (offset down for clarity)', ...
     'Color',[0.2 0.6 0.3],'FontSize',9.5,'HorizontalAlignment','center');

% edges
for e = 1:nEdges
    seg = xyS(e:e+1,:);
    if isHinge(e), col = [0.85 0.45 0.1]; lw = 5; else, col = [0.1 0.3 0.6]; lw = 7; end
    plot(ax,seg(:,1),seg(:,2),'-','Color',col,'LineWidth',lw);
end

% nodes: free = circle, fixed (clamped) = red square (staggered label offsets to prevent overlap)
nodeOffsets = [
   -0.06,  0.22;   % node 1
    0.04,  0.24;   % node 2
    0.16,  0.24;   % node 3
   -0.12,  0.24;   % node 4
    0.10,  0.24;   % node 5
    0.00,  0.22;   % node 6
];
for k = 1:nNodes
    if k <= 2
        plot(ax,xyS(k,1),xyS(k,2),'s','MarkerSize',11,'MarkerFaceColor',[0.85 0.1 0.1],'MarkerEdgeColor','k');
    else
        plot(ax,xyS(k,1),xyS(k,2),'o','MarkerSize',10,'MarkerFaceColor','w','MarkerEdgeColor','k','LineWidth',1.5);
    end
    px = xyS(k,1) + nodeOffsets(k,1);
    py = xyS(k,2) + nodeOffsets(k,2);
    plot(ax,[xyS(k,1) px],[xyS(k,2)+0.04 py-0.06],':','Color',[0.55 0.55 0.55],'LineWidth',0.9);
    text(ax,px,py,sprintf('node %d (DOF %d,%d)\nm=%.4f kg',k,2*k-1,2*k,mNode(k)), ...
         'HorizontalAlignment','center','FontSize',8,'BackgroundColor',[1 1 1 0.85],'Margin',1.5);
end

% edge labels (length, EA, and axial stiffness K = EA/L0)
for e = 1:nEdges
    mid = mean(xyS(e:e+1,:),1);
    if isHinge(e)
        hIdx = e/2;
        lab = sprintf('hinge %d\nL=%.2f m, EA=%.0e N\nK_{%d}=%.2e N/m',hIdx,L0(e),EA(e),e,K_seg(e));
        if hIdx == 1
            anchor = [mid(1)+0.02, mid(2)-0.36];
        else
            anchor = [mid(1)+0.18, mid(2)-0.36];
        end
        plot(ax,[mid(1) anchor(1)],[mid(2)-0.02 anchor(2)+0.08],':','Color',[0.7 0.3 0],'LineWidth',0.9);
        text(ax,anchor(1),anchor(2),lab,'HorizontalAlignment','center','FontSize',8, ...
             'Color',[0.65 0.28 0],'BackgroundColor',[1 1 1 0.85],'Margin',1.5);
    else
        pIdx = (e+1)/2;
        lab = sprintf('panel %d: L=%.1f m, EA=%.0e N, K_{%d}=%.2e N/m',pIdx,L0(e),EA(e),e,K_seg(e));
        yOff = -0.14;
        if pIdx == 2, yOff = -0.16; elseif pIdx == 3, yOff = -0.15; end
        text(ax,mid(1),mid(2)+yOff,lab,'HorizontalAlignment','center','FontSize',8.5, ...
             'Color',[0.08 0.22 0.48],'BackgroundColor',[1 1 1 0.80],'Margin',1.5);
    end
end

% hinge bending: torsional spring arcs + separated callout boxes
hingeCalloutPos = [
    0.88,  0.88;   % hinge 1
    2.18,  0.90;   % hinge 2
];
for h = 1:nPanels-1
    for v = [2*h, 2*h+1]
        draw_arc(ax,xyS(v,:),0.11,35,325,[0.85 0.45 0.1]);
    end
    ctr = mean(xyS([2*h 2*h+1],:),1);
    pos = hingeCalloutPos(h,:);
    plot(ax,[ctr(1) pos(1)],[ctr(2)+0.12 pos(2)-0.07],'--','Color',[0.85 0.45 0.1],'LineWidth',0.9);
    text(ax,pos(1),pos(2),sprintf('hinge %d: \\phi_{init}=%+.2f rad \\rightarrow \\phi_{target}=0\nk_\\theta = EI/(2 l_{eff}) = %.0f N\\cdotm/rad', ...
         h,phiInit(h),kTheta),'HorizontalAlignment','center','FontSize',8.5, ...
         'Color',[0.7 0.3 0],'FontWeight','bold','BackgroundColor',[1 0.98 0.94 0.9],'EdgeColor',[0.85 0.45 0.1 0.4]);
end

% damping forces F_damp = -c*v on free nodes (drawn opposite an illustrative velocity direction)
for k = 3:nNodes
    draw_arrow(ax,xyS(k,:)+[0.02 -0.02],xyS(k,:)+[0.02 -0.02]+[0.0 -0.24],[0.5 0 0.6]);
end
text(ax,3.42,0.12,sprintf('F^{damp}_i = -c v_i\nc = %g N\\cdots/m',c), ...
     'Color',[0.5 0 0.6],'FontSize',9,'FontWeight','bold','BackgroundColor',[1 1 1 0.85]);

% bus reaction at clamped nodes
draw_arrow(ax,[-0.02 0.05],[-0.30 0.05],[0.85 0.1 0.1]);   % Rx
draw_arrow(ax,[0 0.05],[0 -0.28],[0.85 0.1 0.1]);          % Ry
draw_arc(ax,[0 0],0.16,200,520,[0.85 0.1 0.1]);            % moment
text(ax,-0.30,-0.46,{'bus reaction (clamp)','R_x, R_y, M_z','= load on the bus'}, ...
     'Color',[0.85 0.1 0.1],'FontSize',8.5,'FontWeight','bold','HorizontalAlignment','center', ...
     'BackgroundColor',[1 1 1 0.85]);

% free tip
text(ax,xyS(nNodes,1)+0.06,xyS(nNodes,2)+0.05,{'free tip:','F_{ext} = 0, M_{ext} = 0'}, ...
     'FontSize',9,'BackgroundColor',[1 1 1 0.85]);

% latch stop
text(ax,3.90,-0.88,'latch: unilateral stop at \phi_{target} (stiffness k_{latch})', ...
     'Color',[0.2 0.6 0.3],'FontSize',9,'FontWeight','bold','HorizontalAlignment','right', ...
     'BackgroundColor',[1 1 1 0.85]);

%% ---------------- annotation table ----------------
axT = axes('Position',[0.05 0.02 0.92 0.24]); axis(axT,'off'); xlim(axT,[0 1]); ylim(axT,[0 1]);
txt = { ...
 sprintf('\\bfDOFs:\\rm  q = [x_1 y_1 ... x_6 y_6]^T  (12).  Fixed (clamped root): nodes 1,2 -> DOFs 1-4 (red squares).  Free: nodes 3-6 -> DOFs 5-12 (8 free).'), ...
 sprintf('\\bfGeometry & K:\\rm  panels L = %.2f m, EA = %.0e N, K = %.2e N/m;  hinges L = %.2f m, EA = %.0e N, K = %.2e N/m;  Voronoi l_{eff} = %.3f m.', Lp,EAp,EAp/Lp,Lh,EAh,EAh/Lh,lBar(2)), ...
 sprintf('\\bfBending stiffness:\\rm  EI_{hinge} = %.1f N\\cdotm^2 (optimized design variable; each hinge fold is split over two vertices);  panels have no internal bending.',EIh), ...
 sprintf('\\bfMass & damping:\\rm  Voronoi masses: end nodes %.3f kg, interior nodes %.4f kg;  panel \\rho = %.2f kg/m, hinge \\rho = %.3f kg/m;  C = c I.', mNode(1),mNode(2),rho,rho*hScale), ...
 sprintf('\\bfInitial & target:\\rm  stowed fold angles \\phi_{init} = [%+.2f, %+.2f] rad,  v(0) = 0;  target lock-out tip speed v_{target} = 0.20 m/s.',phiInit(1),phiInit(2)), ...
 sprintf('\\bfEquation of motion:\\rm  M q'''' + C q'' + \\partial E/\\partial q = R  (R = reactions at fixed DOFs);  Newmark-\\beta / implicit Euler + Newton-Raphson.') };
for i = 1:numel(txt)
    text(axT,0.0,1-0.165*(i-1)-0.07,txt{i},'FontSize',9.8,'Interpreter','tex','VerticalAlignment','middle');
end

try
    exportgraphics(fig,'physical_system.png','Resolution',300);   % R2020a+
    exportgraphics(fig,'physical_system.pdf','ContentType','vector');
catch
    print(fig,'physical_system','-dpng','-r300');                  % older releases
    print(fig,'physical_system','-dpdf');
end

%% ---------------- local functions ----------------
function draw_arrow(ax,p0,p1,col)
    d = p1 - p0;
    plot(ax,[p0(1) p1(1)],[p0(2) p1(2)],'-','Color',col,'LineWidth',2);
    n = norm(d); if n == 0, return; end
    u = d/n; w = [-u(2) u(1)];
    hl = 0.06; hw = 0.03;
    tri = [p1; p1 - hl*u + hw*w; p1 - hl*u - hw*w];
    patch(ax,tri(:,1),tri(:,2),col,'EdgeColor',col);
end

function draw_arc(ax,ctr,r,a0,a1,col)
    a = linspace(a0,a1,60)*pi/180;
    x = ctr(1) + r*cos(a);  y = ctr(2) + r*sin(a);
    plot(ax,x,y,'-','Color',col,'LineWidth',1.8);
    d = [x(end)-x(end-1), y(end)-y(end-1)];  u = d/norm(d);  w = [-u(2) u(1)];
    p1 = [x(end) y(end)];  tri = [p1 + 0.04*u; p1 - 0.02*u + 0.025*w; p1 - 0.02*u - 0.025*w];
    patch(ax,tri(:,1),tri(:,2),col,'EdgeColor',col);
end
