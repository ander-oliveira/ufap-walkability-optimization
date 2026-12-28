"""Offline figures on the actual hexagonal mesh, with projected scale bars."""
import geopandas as gpd
import h3
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

from metaheuristics.core.evaluation import objective_function
from metaheuristics.storage import load_space, solution_from_file
from .report import MAP_SELECTION, save_figure

LABELS = dict(S_saude='Health', S_educacao='Education', S_abastecimento='Food supply',
              S_lazer='Leisure', S_servicos='Services', T_transporte='Transport',
              U_urbanidade='Urban amenities')


def panel(ax, geo, column, title, unit, maximum, diverging=False):
    norm = Normalize(-maximum if diverging else 0, maximum)
    cmap = 'RdBu' if diverging else 'viridis'
    geo.plot(column=column, ax=ax, cmap=cmap, norm=norm, edgecolor='white', linewidth=.28,
             missing_kwds={'color':'#aaaaaa'})
    ax.set_axis_off()
    ax.set_title(title, fontsize=10, loc='left')
    x, y, _, _ = geo.total_bounds
    y -= 170
    ax.plot([x, x+500], [y, y], color='#142533', lw=2)
    ax.annotate('500 m', (x, y), xytext=(0,4), textcoords='offset points', fontsize=7)
    bar = ax.figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=.62, label=unit)
    if unit == 'Count':
        bar.set_ticks(range(int(maximum) + 1))


def best_map_runs(frame):
    """Match the optimizer's max across seeds, retaining manifest order for ties."""
    keys = ['area', 'profile', 'budget', 'method']
    runs = frame.reset_index(drop=True)
    winners = runs.groupby(keys, sort=False)[MAP_SELECTION].idxmax()
    return runs.loc[winners]


def render(root, out, frame, stage, existing=None):
    winners = best_map_runs(frame)
    winners[['area', 'profile', 'budget', 'method', 'seed', 'best_wqi', 'run_id']].to_csv(
        out / 'map_runs.csv', index=False)
    for (area, profile, budget), g in winners.groupby(['area','profile','budget']):
        directory = out / 'maps' / area / profile / f'B{budget}'
        directory.mkdir(parents=True, exist_ok=True)
        space = load_space(root / 'inputs' / area / profile, int(budget))
        state = space.state
        init = objective_function(final_indicator_matrix=state.baseline_matrix)['iqc_values']
        polygons = [Polygon([(lon, lat) for lat,lon in h3.cell_to_boundary(cid)]) for cid in state.h3_ids]
        grid = gpd.GeoDataFrame(dict(cell=state.h3_ids, initial=init), geometry=polygons, crs=4326)
        grid = grid.to_crs(grid.estimate_utm_crs())
        header = f'{stage}  /  {area.replace("_", " ").title()}  /  {profile.replace("_"," ")}  /  B = {budget}'
        crs = f'EPSG {grid.crs.to_epsg()}  ·  Grid north up'
        selected = {}
        for row in g.sort_values('method').itertuples(index=False):
            method = row.method
            folder = root / 'runs' / row.run_id
            plan = solution_from_file(folder / 'allocation.csv', space)
            final = pd.read_csv(folder / 'final_indicators.csv', dtype={'h3_id':str}).set_index('h3_id')
            geo = grid.copy()
            geo['after'] = geo.cell.map(final.WQI)
            geo['gain'] = geo.after - geo.initial
            geo['relative'] = 100 * geo.gain / geo.initial.replace(0, np.nan)
            geo['facilities'] = plan.sum(axis=1)
            geo['run_id'] = row.run_id
            for j, d in enumerate(state.candidate_dimensions):
                geo[LABELS[d]] = plan[:,j].astype(int)
            label = f'{method}  /  Best WQI {row.best_wqi:.4f}'
            if not pd.isna(row.seed):
                label += f'  /  Seed {int(row.seed)}'
            selected[method] = geo, label
            geo.to_crs(4326).to_file(directory / (method + '.geojson'), driver='GeoJSON', index=False)
        scale = {c:max(1e-8, *(geo[c].abs().max() for geo,_ in selected.values()))
                 for c in ('gain','relative','facilities')}
        fig_c, axes_c = plt.subplots(1, len(selected), figsize=(4.2*len(selected),4.8),
                                     squeeze=False, layout='constrained')
        fig_c.suptitle(header + '\n' + crs, fontsize=11)
        for ax_c, (method,(geo,label)) in zip(axes_c.flat, selected.items()):
            panel(ax_c, geo, 'gain', label, 'WQI change', scale['gain'], True)
            fig, axes = plt.subplots(2, 3, figsize=(13,8.6), layout='constrained')
            fig.suptitle(header + '\n' + label + '  /  ' + crs, fontsize=12)
            for ax, (column, name, unit) in zip(axes.flat, [
                ('initial','Initial WQI','WQI'), ('after','Post-intervention WQI','WQI'),
                ('facilities','New facilities','Count'), ('gain','Absolute change','WQI change'),
                ('relative','Relative change (grey if undefined)','Change (%)')]):
                panel(ax, geo, column, name, unit, scale.get(column,1), column in ('gain','relative'))
            ax = axes.flat[-1]
            inventory = existing / f'{area}.geojson' if existing else None
            if inventory and inventory.exists():
                pois = gpd.read_file(inventory).to_crs(grid.crs)
                if not pois.geom_type.eq('Point').all():
                    raise ValueError('Expected facility points')
                grid.plot(ax=ax, facecolor='#edf2ef', edgecolor='white')
                pois.clip(grid.union_all()).plot(ax=ax, color='#115667', markersize=3, label='Existing facility')
                ax.legend()
                ax.set_title('Existing facilities', loc='left', fontsize=10)
            else:
                values = geo.gain.to_numpy()
                changes = [int((values > 0).sum()), int((values == 0).sum()), int((values < 0).sum())]
                ax.barh(['Gain','Unchanged','Loss'], changes, color=['#2166ac','#bcc5ca','#b2182b'])
                ax.invert_yaxis()
                ax.set_xlim(0, len(geo)*1.14)
                for i, count in enumerate(changes):
                    ax.text(count+2, i, str(count), va='center', fontsize=9)
                ax.set_title('Cells by WQI change', loc='left', fontsize=10)
                ax.set_xlabel('Number of cells')
                ax.spines[['top','right','left']].set_visible(False)
                ax.set_box_aspect(.72)
            if inventory and inventory.exists():
                ax.set_axis_off()
            save_figure(fig, directory / method)
            fig, axes = plt.subplots(2, 4, figsize=(14,7), layout='constrained')
            fig.suptitle(header + '\n' + label + '  /  ' + crs, fontsize=12)
            for ax,d in zip(axes.flat,state.candidate_dimensions):
                panel(ax, geo, LABELS[d], LABELS[d], 'Count', 1)
            axes.flat[-1].set_axis_off()
            save_figure(fig, directory / (method + '_types'))
        save_figure(fig_c, directory / 'comparison')
    # Use the same verified winners for the original-style, offline maps.
    from .local_maps import render_local
    render_local(root, out / 'context', winners)
