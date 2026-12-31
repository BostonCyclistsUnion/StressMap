'''
Calculate the amount of each stress level within sub-regions (city, neighborhood, council district).

Outputs:
    * a csv with the calculated tables for each region type
    * maps with each region's pie chart of stress levels
    ** raw values
    ** filtered to exclude ways that are not significant for traveling across town
'''
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL
from matplotlib import colorizer
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  #, TextArea, DrawingArea

import LTS_OSM

CRS = 'EPSG:2805' # Massachusetts Mainland https://spatialreference.org/ref/epsg/2805/
AREA_CONVERT = 3.861022e-7 # Convert from m^2 to mi^2
COLOR_SCALE = ['#007191', '#62c8d3', '#f47a00', '#d31f11'] # From https://github.com/BostonCyclistsUnion/LabsWebsiteMap/blob/1caed6ebf02f19a3556ace58faef8e78382d86df/src/Map.jsx#L32
FOLDER_IMG = './img'
FOLDER_OUT = './out'
FOLDER_DATA = 'data'
FOLDER_QUERY = 'query'
FOLDER_PLOT = 'plots'

def create_labs_colormap():
    colors = COLOR_SCALE
    colors = [COLOR_SCALE[0]] + COLOR_SCALE[:2] + ['#eeeeee'] + COLOR_SCALE[2:] + [COLOR_SCALE[-1]]
    colors = colors[::-1]
    colors = [matplotlib.colors.to_rgb(c) for c in colors]

    colorPoints = [
        0.0, 0.4, 
        0.5, 
        0.6, 
        0.75, 
        0.9, 1.0]
    colors = list(zip(colorPoints, colors))

    # print(colors)
    # n_bin = (colorPoints[-1] - colorPoints[0]) * 100  # Discretizes the interpolation into bins
    n_bin = 7 * len(colors)
    cmap_name = 'labs'
    cmap = LinearSegmentedColormap.from_list(cmap_name, colors, N=n_bin)
    print('Created Labs colormap')
    return cmap
CMAP = create_labs_colormap()

# %% Load Data
def load_lts_data(filePath='data/GreaterBoston_4_all_lts.csv'):
    print(f'Loading LTS data from {filePath}...')
    gdf = LTS_OSM.read_lts_csv(filePath)
    gdf.to_crs(CRS, inplace=True)
    gdf = get_centroid(gdf)

    # Reduce bi-directional line pairs
    gdf.drop_duplicates(subset=['osmid', 'geometry_centroid'], inplace=True)

    # Get modification time of file
    # ti_m = os.path.getmtime(path)
    mdate = datetime.fromtimestamp(Path(filePath).stat().st_mtime)
    print(f'\tfile modified at {mdate.strftime("%Y-%m-%d")}')

    print(f'\t...{filePath} loaded and cleaned')
    return gdf, mdate

def load_region(regionName, local=False):
    if local:
        geojsonFolder = '../osm-bikeparking/'
        regionFile = f'{geojsonFolder}data_{regionName}.geojson'
    else:
        print('FIXME: read files from github!!!')

    region = gpd.read_file(regionFile)
    region.to_crs(CRS, inplace=True)
    print(f'\t...Region type [{regionName}] loaded')
    return region

# %% Process Regions Data
def preprocess(regionType, regionData, regions):
    if regionType == 'cities':
        print('\t...Preprocessing cities')
        regionData = preprocess_city(regionData)
    elif regionType == 'neighborhoods':
        print('\t...Preprocessing neighborhoods')
        regionData = preprocess_neighborhood(regionData, regions[0])
    elif regionType == 'council_boston':
        print('\t...Preprocessing Boston council districts')
        regionData = preprocess_council_boston(regionData)
    else:
        print('A new type of region has been discovered!')
    return regionData

def preprocess_city(city):
    # Pre-process city data
    city['population'] = city['population'].str.replace(r'\D', '', regex=True).astype(float) # Remove non-digit values from populations, e.g. commas
    # city.rename(columns={'name': 'city'}, inplace=True)
    city['city'] = city['name']
    city['population'] = city['population'].fillna(-1)
    city = city.astype({"population": "int"})
    city['area_sqmi'] = city.area * AREA_CONVERT # https://spatialreference.org/ref/epsg/2805/
    city = city.sort_values(by='city').reset_index()
    return city

def preprocess_neighborhood(hood, city):
# Pre-process neighborhood data
    # hood.rename(columns={'name': 'neighborhood'}, inplace=True)
    hood['neighborhood'] = hood['name']
    hood['area_sqmi'] = hood.area * AREA_CONVERT # https://spatialreference.org/ref/epsg/2805/

    hoodCentroid = hood[['neighborhood', 'geometry']]
    hoodCentroid['geometry'] = hood.centroid
    hoodCentroid = hoodCentroid.sjoin(city[['city','geometry']], how='inner', predicate='intersects')
    hoodCentroid = hoodCentroid.drop('index_right', axis=1)
    hoodCentroid.set_index('neighborhood', inplace=True)
    hood = hood.join(hoodCentroid['city'], on='neighborhood')
    hood = hood.sort_values(by='neighborhood').reset_index()
    return hood

def preprocess_council_boston(council):
    # Pre-process city council districts data
    council['area_sqmi'] = council.area * AREA_CONVERT # https://spatialreference.org/ref/epsg/2805/
    council.rename(columns={'DISTRICT': 'DistNo', 'LONGNAME': 'District', 'SHORTNAME': 'Dist'}, inplace=True)
    council['name'] = council['District']
    council = council.sort_values(by='District').reset_index()
    return council

def get_centroid(gdf):
    gdf['geometry_way'] = gdf['geometry']
    gdf['geometry_centroid'] = gdf.centroid
    return gdf

def swtich_gdf_geometry(gdf, newGeometry):
    gdf['geometry'] = gdf[f'geometry_{newGeometry}']
    return gdf

def get_way_length(gdf):
    gdf['length'] = swtich_gdf_geometry(gdf, 'way').length
    return gdf

def get_name_col(df):
    '''
    Finds the column name for the type of region when it could be e.g. `District`, `City`, or `Neighborhood`
    '''
    nameCol = df.columns.to_list()
    nameCol.remove('LTS')
    nameCol.remove('length')
    return nameCol[0]

def ensure_four_lts(ltsLen):
    nameCol = get_name_col(ltsLen)
    name = ltsLen[nameCol].unique()

    for v in name:
        newRows = []
        for lts in ['1.0', '2.0', '3.0', '4.0']: # May want to remove other ratings e.g. 0.0 or 5.0 that could be placeholders and make their way into this stage
            if lts not in ltsLen[ltsLen[nameCol] == v]['LTS'].to_list():
                newRows.append([lts, v, 0.0])
                print(f'\tAdded LTS {lts} to {v}')
        newRowsdf = pd.DataFrame(newRows, columns=['LTS',nameCol, 'length'])
        ltsLen = pd.concat([ltsLen, newRowsdf])
        # print(ltsLen)
    return ltsLen

def ensure_four_lts_series(ltsSeries):
    for lts in ['1.0', '2.0', '3.0', '4.0']:
        if lts not in ltsSeries.index.to_list():
            ltsSeries = pd.concat([ltsSeries, pd.Series([0], index=[lts])])

    ltsSeries = ltsSeries.sort_index()

    return ltsSeries

def spatial_join(gdf, region, cols):
    print('\t...Conducting spatial join')
    print(f'\t\t{gdf.shape=}')
    gdf = gdf.sjoin(region[cols + ['geometry']], how='inner', predicate='intersects')
    gdf = gdf.drop('index_right', axis=1)
    print(f'\t\t{gdf.shape=}')
    # print(f'gdf Columns: {gdf.columns[-5:]}')
    return gdf

def get_stats(gdf, cols, outCSV, outFilter=False):
    '''
    gdf: geopandas dataframe to save summary stats for
    cols: [list] of column names to groupby
    outCSV: base filename for csv to save
    outFilter: [list] of indecies to limit saved output of. Use to eliminate cities outside of analaysis area due to ways crossing borders
    '''
    print('\t...Calculating summary statistics')
    sumFwd = gdf.groupby(cols + ['LTS_fwd', 'highway'])['length'].sum().rename_axis(cols + ['LTS', 'highway'])
    sumRev = gdf.groupby(cols + ['LTS_rev', 'highway'])['length'].sum().rename_axis(cols + ['LTS', 'highway'])
    sumLTS = sumFwd + sumRev
    sumLTS = sumLTS.reset_index()
    sumLTS.fillna(0, inplace=True)
    if outFilter:
        sumLTS = sumLTS[sumLTS.iloc[:,0].isin(outFilter)]
    sumLTS.to_csv(Path(FOLDER_OUT, f'{outCSV}.csv'))
    print(f'\tSaved {outCSV}.csv')

    highwayFilter = [
        'residential', # Current LTS method defaults to low LTS and is poorly calibrated. While residential streets need traffic calming and are critical to the bike network, the focus of improving the bike network needs to start with streets with significant destinations and roads to travel across the city efficiently.
        'service', # Not primary parts of network, eliminates driveways, etc.
        'construction', # Not yet built
        'emergency_bay', # Shouldn't be part of the bike network
        'footway', 'pedestrian', 'path', # Removes crossings and other places where biking may be allowed but not designated nor part of the street network. Future work could use multiple tags to filter more specicifcally.
        ]
    print('\t\tdrop highway filter')
    sumLTS.drop(sumLTS[sumLTS['highway'].isin(highwayFilter)].index, inplace=True)
    print('\t\tnon 0.0')
    sumLTS = sumLTS[sumLTS['LTS']!='0.0']
    sumLTS = ensure_four_lts(sumLTS)
    sumLTS.to_csv(Path(FOLDER_OUT,f'{outCSV}_filtered.csv'))
    print(f'\tSaved {outCSV}_filtered.csv, removing `highway`= {highwayFilter}')

    # Calculate an overall stress grade
    ltsWeights = [1.0, 0.8, 0.2, 0.0]
    col1 = sumLTS.columns[0]
    # print('\t\tltsLen')
    ltsLen = sumLTS.groupby(['LTS', col1])['length'].sum().reset_index()
    ltsLen = ensure_four_lts(ltsLen)
    # print('\t\tregionLen')
    regionLen = ltsLen.reset_index().groupby([col1])['length'].sum().reset_index()
    ltsGrades = []
    for i, rL in regionLen.iterrows():
        # print(f'\t\t{i}')
        ltsLens = ltsLen[ltsLen[col1] == rL[col1]].sort_values(by='LTS')['length']
        totalLen = regionLen[regionLen[col1] == rL[col1]]['length'].iloc[0]
        ltsPercent = ltsLens / totalLen
        # print('\t\tltsGrade')
        ltsGrade = int(np.floor(np.sum(ltsPercent * ltsWeights) * 100))
        ltsGrades.append([rL[col1], ltsGrade])
    ltsGrades = pd.DataFrame(ltsGrades, columns=['name', 'LTS_grade']).set_index('name')
    ltsGrades.to_csv(Path(FOLDER_OUT, f'{outCSV}_grades.csv'))
    print(f'\tSaved {outCSV}_grades.csv')

    return sumLTS, ltsGrades

def plot_region(dfRegion, sumLTS, layout, posData, mdate):
    fig, ax = plt.subplots(
        1,1, 
        figsize=(9,9),
        )

    width = layout['width'] - layout['width_reduction']
    height = layout['height'] - layout['height_reduction']

    posData = posData.sort_index()
    
    nanrows = posData.loc[posData['x_axes'].isna()]
    nanrows.to_csv(Path(FOLDER_OUT,f'unplotted_{sumLTS.columns[0]}.csv'))
    posData.dropna(subset=['x_axes','y_axes'], inplace=True)
    print(f'Unable to plot due to lack of position info: {nanrows.index.to_list()}')

    # print(f'dfRegion before check entries in sumLTS: {dfRegion.shape}')
    dfRegion = dfRegion[dfRegion[sumLTS.columns[0]].isin(sumLTS.iloc[:,0])].reset_index().drop(columns=['level_0', 'index'])
    # print(f'dfRegion after remove entries missing from sumLTS: {dfRegion.shape}')
    
    dfRegion = pd.merge(
        left=dfRegion, 
        right=posData, 
        left_on='name', 
        right_index=True)

    maRiver = MA_RIVER.overlay(dfRegion, how='intersection') # Only rivers in analysis area
    dfRegion = dfRegion.overlay(MA_LAND, how='intersection') # Remove oceans
    dfRegion = dfRegion.overlay(MA_RIVER, how='difference') # Remove rivers

    # CMAP = create_labs_colormap()
    dfRegion.plot(
        # cmap=CMAP,
        # column=dfRegion['LTS_grade']/100,
        color=dfRegion['color'],
        edgecolor='black',
        ax=ax,
        aspect='equal',
        # label='Stress Grades',
        # legend=True,
        # legend_kwds={"orientation": "horizontal"},
        )
    maRiver.plot(
        color='gray', 
        ax=ax
        )

    ax.axis(False)
    ax.set_title(
        layout['title'],
        wrap=True,
        fontdict={
            'size': 16,
            'weight': 'bold'
        }
        )

    cr = colorizer.Colorizer(
        # norm=norm,
        cmap=CMAP)
    fig.colorbar(
        colorizer.ColorizingArtist(cr), 
        ax=ax,
        location='bottom',
        label='Bike Comfort Grade',
        pad=0.0,
        shrink=1.1,
        aspect=30,
        format=matplotlib.ticker.PercentFormatter(xmax=1,symbol=None),
        )

    # bbox = ax.get_position()  
    # transData = ax.transData + fig.transFigure.inverted()

    posData[['x_fig', 'y_fig']] = (ax.transAxes + fig.transFigure.inverted()).transform(posData[['x_axes','y_axes']])

    # regionCentroid = dfRegion.centroid.get_coordinates(ignore_index=True)
    dfRegion[['region_centroid_x', 'region_centroid_y']] = dfRegion.centroid.get_coordinates(ignore_index=True)
    # print(regionCentroid)
    # print(posData)
    for r, posRegion in posData.iterrows():
        # print(f'Adding [{r}] to figure')
        region = dfRegion[dfRegion['name'] == posRegion.name]
        # print(f'{r} | {posRegion.name} | {region['name']}')      

        # Add annotation to a region on the plotted map (e.g. district number)
        if ('pie_annotation' in posRegion) and (posRegion['pie_annotation'] is not None):
            # print(f'Drawing annotation for [{r}]')
            coords_centroid = region[['region_centroid_x', 'region_centroid_y']].values.flatten().tolist()
            # print(f'\tcentroid coords: {coords_centroid}')
            if posRegion['pie_annotation_off'] is None:
                coords_annotation = coords_centroid
            else:
                coords_annotation = list(np.array(coords_centroid) + np.array(posRegion['pie_annotation_off']))
                # print(f'\tannotation coords: {coords_annotation}')
            # x_fig, y_fig = transData.transform(coords)
            ax.annotate(
                posRegion['pie_annotation'],
                xytext=(coords_annotation), textcoords='data',
                xy=posRegion[['x_axes','y_axes']], xycoords='axes fraction',
                # arrowprops={
                #     'arrowstyle': "-",
                #     'connectionstyle': "arc3"
                #     }
                )

        # print(f'Plotting pie chart for [{r}]')
        pie_ax = fig.add_axes([posRegion['x_fig'] - width/2, posRegion['y_fig'] - height/2, width, height], aspect='equal')
        pieData = sumLTS[sumLTS[sumLTS.columns[0]] == r].groupby('LTS')['length'].sum()
        # pieData = pieData / pieData.sum()
        pieData = list(pieData)
        # print(pieData)
        pie_ax.pie(pieData, 
            # labels=sumLTS[sumLTS['District']==region['District']]['LTS'],
            startangle=90, colors=COLOR_SCALE
            )

        if 'pie_subtitle' in posRegion.index.to_list():
            pieTitle = f'{posRegion.name}\n{region[posRegion.pie_subtitle].values[0]}'
        else:
            pieTitle = posRegion.name
        pie_ax.set_title(
            pieTitle, 
            y=1.0, pad=-3, 
            fontdict={'size': 7},
            # backgroundcolor=(1,1,1,0.8),
            bbox={
                'boxstyle': "round",
                'facecolor': (1,1,1,0.8),                
                'edgecolor': (0.8,0.8,0.8),
                },
            zorder=0
            )

        pie_ax.annotate(
            posRegion['LTS_grade'],
            xytext=(0.0, 0.0), textcoords='offset points',
            xy=(0.5, 0.5), xycoords='axes fraction',
            va='center', ha='center',
            bbox={
                'boxstyle': "circle,pad=0.3",
                'fc': "white"
                }
            )

    # Add LTS icons/descriptions
    for i in [1,2,3,4]:
        filename = Path(FOLDER_IMG,f'lts_legend_Layer {i}.png')
        with PIL.Image.open(filename) as arr_img:
            imagebox = OffsetImage(arr_img, zoom=0.5)
        imagebox.image.axes = ax

        x = 0.075 + (4-i) * 0.28
        ab = AnnotationBbox(
            imagebox, xy=(x, -0.2),
            # xybox=(120., -80.),
            xycoords='axes fraction',
            boxcoords="offset points",
            pad=0.5,
            bboxprops={'alpha': 0.0}
            )
        ax.add_artist(ab)

    # Add BCU Labs logo/info
    filename = Path(FOLDER_IMG,'labs_logo.png')
    with PIL.Image.open(filename) as arr_img:
        imagebox = OffsetImage(arr_img, zoom=0.03)
    imagebox.image.axes = ax
    xyLogo = (0, 0.12)
    ab = AnnotationBbox(
        imagebox, xy=xyLogo,
        xycoords='axes fraction',
        boxcoords="offset points",
        pad=0.5,
        bboxprops={'alpha': 0.0}
        )
    ax.add_artist(ab)
    ax.annotate(
        'BCU Labs',
        xytext=(0.0, -40.0), textcoords='offset points',
        xy=xyLogo, xycoords='axes fraction',
        va='center', ha='center',
        color=(11/255,55/255,126/255),
        weight='bold',
        )
        
    ax.annotate(
        f'Labs.BostonCyclistsUnion.org    -    Data as of {mdate.strftime("%Y-%m-%d")} from OpenStreetMap',
        xytext=(0.0, 0.0), textcoords='offset points',
        xy=(0.5, 0), xycoords='axes fraction',
        va='bottom', ha='center',
        color=(11/255,55/255,126/255,0.5)
        )

    # fig.tight_layout()

    plt.savefig(
        Path(FOLDER_OUT,f'plot_[{layout['filename']}].png'), 
        bbox_inches ="tight",
        dpi=300,
        )

def grades_to_cmap(df):
    # print('adding colors to df')
    # CMAP = create_labs_colormap()
    
    # df['color'] = CMAP(df['LTS_grade']/100)
    cmapArray = CMAP(df['LTS_grade']/100)
    df['color'] = [tuple(row) for row in cmapArray]
    # print(df[['LTS_grade', 'color']].sort_values(by='LTS_grade'))

    return df

def pie_pos(x, y, style='all', width=0.14, height=0.15):
    '''
    Take a gridded position for a pie chart and return the xy coords to place on the map.

    style: where to base the position grid. 
        [all]: over the full figure
        [right/left]: offset to the side of the figure
    width/height: Axes percent size of pie chart
    '''
    hSlots = np.floor(1/width)
    vSlots = np.floor(1/height)

    height = 1/vSlots
    width = 1/hSlots

    if style == 'all':
        xCoord = x*width + width/2
        yCoord = y*height + height/2
    elif style == 'left':
        xCoord = -(x*width + width/2)
        yCoord = y*height + height/2
    elif style.startswith('left_'):
        xCoord = (x*width + width/2) - width*int(style.replace('left_', ''))
        yCoord = y*height + height/2
    elif style == 'right':
        xCoord = x*width + width/2 + 1
        yCoord = y*height + height/2
    else:
        print(f'Unknown pie_pos() style: [{style}]')

    # print(f'{hSlots=:.0f} | {vSlots=:.0f}')
    # print(f'{xCoord:0.3f}, {yCoord:0.3f}')
    # print(f'{hSlots}, {width:.3f}, {xCoord:0.3f} | {vSlots}, {height:.3f}, {yCoord:0.3f}')
    return xCoord, yCoord

def plot_all(regions, regionsStats, regionsGrades, mdate):
    for n in [0,1,2]:
        # dfRegion = regions[n]
        if n==0: # Cities
            layout, posData = plot_layout_city(regionsGrades[n])
        elif n==1: # Neighborhoods
            layout, posData = plot_layout_neighborhood(regionsGrades[n])    
        elif n==2: # Boston Council
            layout, posData = plot_layout_council(regionsGrades[n])
        # sumLTS = regionsStats[n]

        posData = posData.sort_index()

        plot_region(regions[n], regionsStats[n], layout, posData, mdate)

LAYOUT = { # Standard graph layout parameters
    # Size of grid for pie charts
    'height': 0.1,
    'width': 0.1,
    # How much smaller the pie charts should be from the grid, for spacing and text overlap
    'height_reduction': 0.02,
    'width_reduction': 0.02,
}

def plot_layout_city(grades):
    layout = LAYOUT
    layout['filename'] = 'Bike Comfort by City'
    layout['title'] = 'Boston is falling behind its neighborhoods in Bike Comfort'
    layout['height'] = 0.17
    layout['width'] = 0.17
    
    style = 'all'
    offX = 0.5
    offY = 0.3

    posData = pd.DataFrame(
        [            
            ['Boston',      *pie_pos(0 +offX, 0 +offY, style=style, height=layout['height'], width=layout['width']), None],
            ['Cambridge',   *pie_pos(1 +offX, 0 +offY, style=style, height=layout['height'], width=layout['width']), None],
            ['Somerville',  *pie_pos(2 +offX, 0 +offY, style=style, height=layout['height'], width=layout['width']), None],
            ['Brookline',   *pie_pos(3 +offX, 0 +offY, style=style, height=layout['height'], width=layout['width']), None],
        ], columns=['pie_title', 'x_axes', 'y_axes', 'pie_annotation']
        ).set_index('pie_title')
    posData = pd.concat([posData, grades], axis=1)
    posData = grades_to_cmap(posData)

    return layout, posData

def plot_layout_neighborhood(grades):
    layout = LAYOUT
    layout['filename'] = 'Bike Comfort by Neighborhood'
    layout['title'] = "Only a few of Boston's neighborhoods have higher Bike Comfort than the worst Cambridge neighborhoods"
    layout['height'] = 0.14
    layout['width'] = 0.14
    layout['width_reduction'] = 0.05
    layout['height_reduction'] = 0.03
    
    cam = 'left_2'
    bos = 'right'
    offXb = -1.0
    offYb = 0.0

    # print(grades)
    posData = pd.DataFrame(
        [
            ['Allston',         *pie_pos(0 +offXb,  6 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Back Bay',        *pie_pos(1 +offXb,  6 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Bay Village',     *pie_pos(2 +offXb,  6 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Beacon Hill',     *pie_pos(3 +offXb,  6 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Brighton',        *pie_pos(0 +offXb,  5 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Charlestown',     *pie_pos(1 +offXb,  5 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Chinatown',       *pie_pos(2 +offXb,  5 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Dorchester',      *pie_pos(3 +offXb,  5 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Downtown',        *pie_pos(0 +offXb,  4 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['East Boston',     *pie_pos(1 +offXb,  4 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Fenway-Kenmore',  *pie_pos(2 +offXb,  4 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Harbor Islands',  *pie_pos(3 +offXb,  4 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Hyde Park',       *pie_pos(0 +offXb,  3 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Jamaica Plain',   *pie_pos(1 +offXb,  3 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Leather District',*pie_pos(2 +offXb,  3 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Longwood',        *pie_pos(3 +offXb,  3 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Mattapan',        *pie_pos(0 +offXb,  2 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Mission Hill',    *pie_pos(1 +offXb,  2 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['North End',       *pie_pos(2 +offXb,  2 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Riverside',       *pie_pos(3 +offXb,  2 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Roslindale',      *pie_pos(0 +offXb,  1 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Roxbury',         *pie_pos(1 +offXb,  1 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['Seaport',         *pie_pos(2 +offXb,  1 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['South Boston',    *pie_pos(3 +offXb,  1 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['South End',       *pie_pos(0 +offXb,  0 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['West End',        *pie_pos(1 +offXb,  0 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            ['West Roxbury',    *pie_pos(2 +offXb,  0 +offYb, style=bos, height=layout['height'], width=layout['width']), None],
            
            ['Baldwin',                 *pie_pos(0, 6, style=cam, height=layout['height'], width=layout['width']), None],
            ['Cambridge Highlands',     *pie_pos(1, 6, style=cam, height=layout['height'], width=layout['width']), None],
            ['Cambridgeport',           *pie_pos(0, 5, style=cam, height=layout['height'], width=layout['width']), None],
            ['East Cambridge',          *pie_pos(1, 5, style=cam, height=layout['height'], width=layout['width']), None],
            ['MIT',                     *pie_pos(0, 4, style=cam, height=layout['height'], width=layout['width']), None],
            ['Mid-Cambridge',           *pie_pos(1, 4, style=cam, height=layout['height'], width=layout['width']), None],
            ['Neighborhood Nine',       *pie_pos(0, 3, style=cam, height=layout['height'], width=layout['width']), None],
            ['North Cambridge',         *pie_pos(1, 3, style=cam, height=layout['height'], width=layout['width']), None],
            ['Strawberry Hill',         *pie_pos(0, 2, style=cam, height=layout['height'], width=layout['width']), None],
            ['The Port',                *pie_pos(1, 2, style=cam, height=layout['height'], width=layout['width']), None],
            ['Wellington-Harrington',   *pie_pos(0, 1, style=cam, height=layout['height'], width=layout['width']), None],
            ['West Cambridge',          *pie_pos(1, 1, style=cam, height=layout['height'], width=layout['width']), None],
        ], columns=['pie_title', 'x_axes', 'y_axes', 'pie_annotation']
        ).set_index('pie_title')
    posData = pd.concat([posData, grades], axis=1)
    posData = grades_to_cmap(posData)

    return layout, posData

def plot_layout_council(grades):
    layout = LAYOUT
    layout['filename'] = 'Bike Comfort by Boston Council'
    layout['title'] = 'Boston Council District Bike Comfort Grades'
    layout['height'] = 0.16
    layout['width'] = 0.14
    layout['height_reduction'] = 0.03
    
    offX = -1.0
    offY = 0.3
    style = 'right'

    posData = pd.DataFrame(
        [
            ['District 1', 'Councilor', *pie_pos(-1 +offX, 2 +offY, style=style, height=layout['height'], width=layout['width']), '1', None],
            ['District 2', 'Councilor', *pie_pos(-0 +offX, 2 +offY, style=style, height=layout['height'], width=layout['width']), '2', None],
            ['District 3', 'Councilor', *pie_pos(-2 +offX, 1 +offY, style=style, height=layout['height'], width=layout['width']), '3', [-1700,0]],
            ['District 4', 'Councilor', *pie_pos(-1 +offX, 1 +offY, style=style, height=layout['height'], width=layout['width']), '4', None],
            ['District 5', 'Councilor', *pie_pos(-0 +offX, 1 +offY, style=style, height=layout['height'], width=layout['width']), '5', None],
            ['District 6', 'Councilor', *pie_pos(-3 +offX, 0 +offY, style=style, height=layout['height'], width=layout['width']), '6', [0,250]],
            ['District 7', 'Councilor', *pie_pos(-2 +offX, 0 +offY, style=style, height=layout['height'], width=layout['width']), '7', None],
            ['District 8', 'Councilor', *pie_pos(-1 +offX, 0 +offY, style=style, height=layout['height'], width=layout['width']), '8', [250,0]],
            ['District 9', 'Councilor', *pie_pos(-0 +offX, 0 +offY, style=style, height=layout['height'], width=layout['width']), '9', None],
        ], columns=['pie_title', 'pie_subtitle', 'x_axes', 'y_axes', 'pie_annotation', 'pie_annotation_off']
        ).set_index('pie_title')
    posData = pd.concat([posData, grades], axis=1)
    posData = grades_to_cmap(posData)
    
    return layout, posData

def process_data(dataName='GreaterBoston'):

    filePath=f'{FOLDER_DATA}/{dataName}_4_all_lts.csv'

    ltsGDF, mdate = load_lts_data(filePath)
    ltsGDF = get_centroid(ltsGDF)
    ltsGDF = get_way_length(ltsGDF)

    regions = []
    regionsStats = []
    regionsGrades = []
    for regionName, cols in [
        ['cities', ['city']], 
        ['neighborhoods', ['neighborhood']], 
        ['council_boston', ['District', 'Councilor']]
        ]:
        print(f'Processing {regionName}...')
        regionData = load_region(regionName, True)
        regionData = preprocess(regionName, regionData, regions)
        ltsGDF = spatial_join(ltsGDF, regionData, cols)
        regions.append(regionData)

        if regionName == 'cities':
            regionStats, ltsGrades = get_stats(ltsGDF, cols, f'total_{regionName}', ['Boston', 'Cambridge', 'Somerville', 'Brookline'])
        else:
            regionStats, ltsGrades = get_stats(ltsGDF, cols, f'total_{regionName}')
        regionsStats.append(regionStats)
        regionsGrades.append(ltsGrades)

    return ltsGDF, regions, regionsStats, regionsGrades, mdate

MA_LAND = load_region('mass_landonly', True)
MA_LAND = MA_LAND.drop(columns=MA_LAND.columns[:-1])
MA_RIVER = load_region('mass_rivers', True)
MA_RIVER = MA_RIVER.drop(columns=MA_RIVER.columns[:-1])
   
if __name__ == '__main__':
    ltsGDF, regions, regionsStats, regionsGrades, mdate = process_data()
    plot_all(regions, regionsStats, regionsGrades, mdate)
