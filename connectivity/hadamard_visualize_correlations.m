function hadamard_visualize_correlations(scale_info, corr_results)
% hadamard_visualize_correlations
%
% Produces five figures summarising illumination schedule correlations:
%
%   Figure 1 - Within-scale correlation matrices: original vs shifted
%   Figure 2 - Correlation vs block separation: original vs shifted per scale
%   Figure 3 - Neighbour correlations H/V/D: original vs shifted
%   Figure 4 - Cross-scale correlation matrix
%   Figure 5 - Reconstruction conditioning: single vs joint pinv error
%
% USAGE
%   hadamard_visualize_correlations(scale_info, corr_results)

n_scales    = numel(scale_info);
block_sizes = cellfun(@(s) s.block_size, scale_info);
has_shift   = isfield(scale_info{1}, 'corr_shift');

n_cm = 256;
bot  = [linspace(0.70,1,n_cm/2)', linspace(0.18,1,n_cm/2)', linspace(0.16,1,n_cm/2)'];
top  = [linspace(1,0.18,n_cm/2)', linspace(1,0.27,n_cm/2)', linspace(1,0.78,n_cm/2)'];
cmap = [bot; top];

n_panel_cols = 1 + has_shift;

figure('Name','Within-scale correlation matrices', ...
       'Units','normalized','Position',[0.01 0.05 0.96 0.85]);

for s = 1:n_scales
    for pass = 1:n_panel_cols
        if pass == 1
            R   = corr_results{s}.R_within;
            tag = 'original';
            cr  = corr_results{s};
        else
            R   = scale_info{s}.corr_shift.R_within;
            tag = sprintf('shifted [%d,%d] px', scale_info{s}.shift_yx(1), scale_info{s}.shift_yx(2));
            cr  = scale_info{s}.corr_shift;
        end
        max_disp = 60;
        if size(R,1) > max_disp
            idx = round(linspace(1,size(R,1),max_disp));
            R   = R(idx,idx);
        end
        panel_idx = (s-1)*n_panel_cols + pass;
        ax = subplot(n_scales, n_panel_cols, panel_idx);
        imagesc(ax, R, [-1 1]);
        colormap(ax, cmap);
        axis(ax,'square');
        title(ax, sprintf('%d px - %s', scale_info{s}.block_size, tag), ...
              'FontSize',8,'FontWeight','normal');
        xlabel(ax,'Block'); ylabel(ax,'Block');
        text(ax,0.03,0.97,sprintf('all: %+.3f\nnbr: %+.3f',cr.mean_r_all,cr.mean_r_neighbour), ...
             'Units','normalized','VerticalAlignment','top', ...
             'FontSize',6.5,'Color','k','BackgroundColor',[1 1 1 0.6]);
        if panel_idx == n_scales*n_panel_cols
            cb = colorbar(ax); cb.Label.String = 'r'; cb.FontSize = 7;
        end
    end
end
sgtitle('Within-scale illumination correlations','FontWeight','normal');

figure('Name','Correlation vs separation: original vs shifted', ...
       'Units','normalized','Position',[0.04 0.08 0.88 0.80]);
for s = 1:n_scales
    ax = subplot(ceil(n_scales/2),2,s);
    hold(ax,'on');
    d_o = corr_results{s}.dist_bins;
    r_o = corr_results{s}.r_by_dist;
    v_o = ~isnan(r_o);
    if any(v_o)
        plot(ax,d_o(v_o),r_o(v_o),'o-','Color',[0.22 0.45 0.70], ...
             'LineWidth',1.2,'MarkerSize',3,'MarkerFaceColor',[0.22 0.45 0.70], ...
             'DisplayName','original');
    end
    if has_shift
        d_s = scale_info{s}.corr_shift.dist_bins;
        r_s = scale_info{s}.corr_shift.r_by_dist;
        v_s = ~isnan(r_s);
        if any(v_s)
            plot(ax,d_s(v_s),r_s(v_s),'s--','Color',[0.84 0.38 0.12], ...
                 'LineWidth',1.0,'MarkerSize',3,'MarkerFaceColor',[0.84 0.38 0.12], ...
                 'DisplayName','shifted');
        end
    end
    yline(ax,0,'k--','LineWidth',0.6,'Alpha',0.4,'HandleVisibility','off');
    ylim(ax,[-1.1 1.1]); grid(ax,'on'); box(ax,'on');
    title(ax,sprintf('%d px blocks',scale_info{s}.block_size),'FontSize',8,'FontWeight','normal');
    xlabel(ax,'Block separation'); ylabel(ax,'Mean r');
    if s==1, legend(ax,'Location','northeast','FontSize',7); end
end
sgtitle('Correlation vs block separation - original vs shifted','FontWeight','normal');

figure('Name','Neighbour correlations: original vs shifted', ...
       'Units','normalized','Position',[0.04 0.55 0.60 0.38]);
ax3 = axes; hold(ax3,'on');
x = 1:n_scales; w = 0.14;
offsets_o = [-1.5*w, -0.5*w, 0.5*w];
offsets_s = [ 0.5*w,  1.5*w, 2.5*w];
cols_o = [0.22 0.45 0.70; 0.20 0.63 0.45; 0.84 0.45 0.20];
cols_s = [0.55 0.75 1.00; 0.60 0.90 0.75; 1.00 0.72 0.50];
dirs   = {'H','V','D'};
fields = {'mean_r_horiz','mean_r_vert','mean_r_diag'};
for d = 1:3
    vals_o = cellfun(@(c) c.(fields{d}), corr_results);
    bar(ax3,x+offsets_o(d),vals_o,w,'FaceColor',cols_o(d,:),'EdgeColor','none','DisplayName',['orig ' dirs{d}]);
    if has_shift
        vals_s = cellfun(@(si) si.corr_shift.(fields{d}), scale_info);
        bar(ax3,x+offsets_s(d),vals_s,w,'FaceColor',cols_s(d,:),'EdgeColor','none','DisplayName',['shift ' dirs{d}]);
    end
end
yline(ax3,0,'k-','LineWidth',0.8,'Alpha',0.5,'HandleVisibility','off');
set(ax3,'XTick',x,'XTickLabel',arrayfun(@(b) sprintf('%d px',b),block_sizes,'UniformOutput',false));
ylabel(ax3,'Mean Pearson r'); ylim(ax3,[-1.1 0.5]);
title(ax3,'Neighbour correlations H/V/D - original vs shifted','FontWeight','normal');
legend(ax3,'Location','southeast','FontSize',7,'NumColumns',2);
grid(ax3,'on'); box(ax3,'on');

cross_mat = nan(n_scales,n_scales);
for sb = 2:n_scales
    if isfield(corr_results{sb},'cross_scale') && ~isempty(corr_results{sb}.cross_scale)
        for sa = 1:sb-1
            cs = corr_results{sb}.cross_scale{sa};
            if ~isempty(cs)
                cross_mat(sa,sb) = cs.mean_r;
                cross_mat(sb,sa) = cs.mean_r;
            end
        end
    end
end

figure('Name','Cross-scale correlation matrix', ...
       'Units','normalized','Position',[0.35 0.55 0.30 0.38]);
ax4 = axes;
disp_mat = cross_mat;
for s = 1:n_scales, disp_mat(s,s) = 0; end
imagesc(ax4,disp_mat,[-1 1]); colormap(ax4,cmap); axis(ax4,'square');
cb4 = colorbar(ax4); cb4.Label.String = 'Mean r'; cb4.FontSize = 8;
lbl = arrayfun(@(b) sprintf('%d px',b),block_sizes,'UniformOutput',false);
set(ax4,'XTick',1:n_scales,'XTickLabel',lbl,'XTickLabelRotation',45, ...
        'YTick',1:n_scales,'YTickLabel',lbl,'FontSize',8);
title(ax4,'Cross-scale illumination correlations (target: ~0)','FontWeight','normal');
for sa = 1:n_scales
    for sb = 1:n_scales
        if sa==sb || isnan(disp_mat(sa,sb)), continue; end
        text(ax4,sb,sa,sprintf('%.2f',disp_mat(sa,sb)), ...
             'HorizontalAlignment','center','VerticalAlignment','middle', ...
             'FontSize',7,'Color',ternary_color(disp_mat(sa,sb)));
    end
end

if has_shift
    figure('Name','Reconstruction conditioning: single vs joint', ...
           'Units','normalized','Position',[0.65 0.55 0.32 0.38]);
    ax5 = axes;
    err_single = zeros(1,n_scales);
    err_joint  = zeros(1,n_scales);
    for s = 1:n_scales
        H  = double(scale_info{s}.H_exp);
        Hp = scale_info{s}.H_pinv;
        err_single(s) = max(abs(Hp*H - eye(size(H,2))),[], 'all');
        Hj    = scale_info{s}.H_pinv_joint;
        Hfull = [H; scale_info{s}.H_exp_shift_eff];
        err_joint(s) = max(abs(Hj*Hfull - eye(size(Hfull,2))),[], 'all');
    end
    x = 1:n_scales;
    plot(ax5,x,err_single,'o-','Color',[0.22 0.45 0.70],'LineWidth',1.5, ...
         'MarkerSize',5,'MarkerFaceColor',[0.22 0.45 0.70],'DisplayName','single');
    hold(ax5,'on');
    plot(ax5,x,err_joint,'s-','Color',[0.84 0.38 0.12],'LineWidth',1.5, ...
         'MarkerSize',5,'MarkerFaceColor',[0.84 0.38 0.12],'DisplayName','joint');
    yline(ax5,0.1,'k--','LineWidth',0.8,'Alpha',0.5,'HandleVisibility','off');
    text(ax5,1.05,0.12,'acceptable threshold','FontSize',7,'Color',[0.4 0.4 0.4]);
    set(ax5,'XTick',x,'XTickLabel', ...
        arrayfun(@(b) sprintf('%d px',b),block_sizes,'UniformOutput',false));
    ylabel(ax5,'max|H_pinv cdot H - I|');
    title(ax5,'Reconstruction error: single vs joint','FontWeight','normal');
    legend(ax5,'Location','northwest','FontSize',8);
    grid(ax5,'on'); box(ax5,'on'); ylim(ax5,[0 1.1]);
end

end


function c = ternary_color(v)
if abs(v) > 0.5, c = 'w'; else, c = 'k'; end
end