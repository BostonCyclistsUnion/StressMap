'''
Level of Traffic Stress maps with Open Street Map

This calculates Level of Traffic Stress from Open Street Map data. It uses 
the [osmnx](https://osmnx.readthedocs.io/en/stable/) Python package to download a street network.

Each function that saves a file will check if it already exists. If a file does not exist, 
subsequent files will also be overwritten. This means to rerun from a given point, you can
just delete the file that is created at that stage. Files are numbered in the folder in order
of generation.
'''

import json
import time
import random
# import yaml
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import geopandas as gpd

# import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

# import datetime
import requests
from pandas.api.types import CategoricalDtype

# import matplotlib
# from matplotlib import pyplot as plt
# from mpl_toolkits.axes_grid1 import make_axes_locatable
from tqdm import tqdm

import lts_functions as lts

ox.settings.use_cache = False 
# Cache built up deleted ways (un-separated cycleways). When rebuilding, don't want to keep old 
# data on accident. Unless explicitly called for (or data deleted), most processing is done on saved
# data anyway.

useragent = {'User-Agent': 'bcu-labs'}

dataFolder = 'data'
queryFolder = 'query'
elements = ['ways', 'nodes', 'relations']

PUBLIC_OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

OVERWRITE = False

# %% Functions
def check_files(region):
    # WIP: plan to better check what files exist and skip steps without unessesary file loads
    
    fileList = {
        'queryFile': Path('query') / (region + '.query'),
        'osmjsonFile': '',
        'waytagsFile': '',
        'graphFile': '',
        'allLtsFile': '',
        'gdfNodeFile': '',
        'ltsGraphFile': '',
    }

    for file in fileList:
        pass
    


def build_query(region, key, value):
    global OVERWRITE
    for element in elements:
        basepath = Path(f'{queryFolder}/base_{element}.query')
        outpath = Path(f'{queryFolder}/{region}_{element}.query')
        if outpath.exists():
            print(f"{region} {element} query already exists")
        else:
            OVERWRITE = True
            with basepath.open(mode='r') as f:
                data = f.read()
                data = data.replace('KEY', key)
                data = data.replace('VALUE', value)

            with outpath.open(mode='w') as f:
                f.write(data)

            print(f'{outpath} created')

def download_osm(region):
    '''

    https://towardsdatascience.com/loading-data-from-openstreetmap-with-python-and-the-overpass-api-513882a27fd0
    '''
    global OVERWRITE
    for element in elements:
        queryFilepath = Path(f'{queryFolder}/{region}_{element}.query')
        if element == 'ways':
            dataFilepath = Path(f'{dataFolder}/{region}_1.json')
        else:
            dataFilepath = Path(f'{dataFolder}/{region}_{element}.json')

        if dataFilepath.exists and (OVERWRITE is False):
            print(f'OSM data already downloaded for {region} {element}')
        else:
            OVERWRITE = True
            with open(queryFilepath, 'r') as f:
                lines = f.readlines()
            overpass_query = ''.join(lines).replace('\n','').replace('  ','')
            # print(overpass_query)

            print(f'Downloading OSM {element} for {region}...')
            response_code = None
            while response_code != 200:
                time.sleep(5)
                overpass_url = random.choice(PUBLIC_OVERPASS_ENDPOINTS)
                print(f'Contacting {overpass_url}...')
                try:
                    response = requests.get(overpass_url,
                                            headers=useragent,
                                            params={'data': overpass_query},
                                            timeout=60*1)
                    response_code = response.status_code
                    # print(f'\tRecieved response of {response_code} from server')
                except Exception as e:
                    print(f'\tFailed in contacting the server: {e}')
                    response_code = '[failed to get response]'

                if response_code == 502:
                    print(f'\tRecieved response of {response_code} from server')
                elif response_code == 504:
                    print(f'\tRecieved response of {response_code} from server')
                else:
                    print(f'\tRecieved response of {response_code} from server, trying to read data...')
                    try:
                        if 'response' in locals():
                            data = response.json()
                        else:
                            response_code = 'Nothing to decode'
                            print(f'\t...{response_code}')                            
                    except Exception as e:
                        print("Failed to decode JSON from overpass: ", file=sys.stderr)
                        print(response, file=sys.stderr)
                        print(response.text, file=sys.stderr)
                        response_code = 'Failed to decode'

            print(f'\tDownloaded OSM {element} for {region}')

            with open(dataFilepath, 'w') as f:
                json.dump(data, f)
                print(f'Saved {region} map {element}')
            if element is not elements[-1]:
                time.sleep(5) # Try not to ask for data too fast

def extract_tags(region):
    '''
    Extract OSM tags to use in download
    '''
    global OVERWRITE
    # load the data
    wayTagsCSV = os.path.join(dataFolder, f'{region}_2_way_tags.csv')

    if os.path.exists(wayTagsCSV) and (OVERWRITE is False):
        way_tags_series = pd.read_csv(wayTagsCSV, index_col=0)['tag']
        print(f'Read {wayTagsCSV}')
    else:
        OVERWRITE = True
        print(f'Finding way tags for {region}...')
        with open(os.path.join(dataFolder, f'{region}_1.json'), 'r') as f:
            data = json.load(f)

        # make a dataframe of tags
        dfs = []

        for element in data['elements']:
            if element['type'] != 'way':
                continue
            df = pd.DataFrame.from_dict(element['tags'], orient = 'index')
            dfs.append(df)

        tags_df = pd.concat(dfs).reset_index()
        tags_df.columns = ["tag", "tagvalue"]

        # count all the unique tag and value combinations
        # tag_value_counts = tags_df.value_counts().reset_index()
        # count all the unique tags
        tag_counts = tags_df['tag'].value_counts().reset_index()

        # explore the tags that start with 'cycleway'
        print(f"Cycleway tags:\n{tag_counts[tag_counts['tag'].str.contains('cycleway')]}")

        way_tags_series = tag_counts['tag'] # all unique tags from the OSM download
        way_tags_series.to_csv(wayTagsCSV)
        print(f'\t{wayTagsCSV} saved.')

    way_tags = list(way_tags_series)

    # add the above list to the global osmnx settings
    ox.settings.useful_tags_way += way_tags
    ox.settings.osm_xml_way_tags = way_tags
    print('Way tags added to osmnx settings.')


def download_data(region):
    '''
    Download data for a given region
    '''
    global OVERWRITE
    # create a filter to download selected data
    # this filter is based on osmfilter = ox.downloader._get_osm_filter("bike")
    # keeping the footway and construction tags
    osmfilter = ('["highway"]["area"!~"yes"]["access"!~"private"]'
                '["highway"!~"abandoned|bus_guideway|corridor|elevator|escalator|motor|'
                'planned|platform|proposed|raceway|steps"]'
                '["service"!~"private"]'
                '["indoor"!~"yes"]'
                '["service"!="parking_aisle"]')

    # check if data has already been downloaded; if not, download
    filepath = f"{dataFolder}/{region}_3.graphml"
    if os.path.exists(filepath) and (OVERWRITE is False):
        # load graph
        print(f"Loading saved graph for {region}")
        G = ox.load_graphml(filepath)
    else:
        OVERWRITE = True
        print(f"Downloading {region} data (this may take some time)...")
        downloading = True
        while downloading:
            try:
                G = ox.graph_from_place(
                    f"{region}, Massachusetts",
                    retain_all=True,
                    truncate_by_edge=True,
                    simplify=False,
                    custom_filter=osmfilter,
                )
                print(f"Saving {region} graph")
                ox.save_graphml(G, filepath)
                downloading = False
            except Exception as e:
                print(f'...Failed to download {region}: \n{e}')
                time.sleep(5)

        # plot downloaded graph - this is slow for a large area
        # fig, ax = ox.plot_graph(G, node_size=0, edge_color="w", edge_linewidth=0.2)
        # ox.plot_graph(G, node_size=0, edge_color="w", edge_linewidth=0.2)

    # convert graph to node and edge GeoPandas GeoDataFrames
    gdf_nodes, gdf_edges = ox.graph_to_gdfs(G)

    print(f'{gdf_edges.shape=}')
    print(f'{gdf_nodes.shape=}')

    return gdf_nodes, gdf_edges

def read_lts_csv(filepath):

    loadCols = ['u','v','key', 'osmid', 'geometry', 'access_aisle', 'access:conditional', 
            'access:disabled', 'access', 'aeroway', 'alt_name', 'area:highway', 
            'area', 'barrier', 'bicycle', 'bridge:movable', 'bridge:name', 
            'bridge', 'bus:conditional', 'bus:lanes:conditional', 'bus', 
            'busway:left', 'busway:right', 'busway', 'change:lanes:forward', 
            'change', 'class:bicycle', 'construction', 'covered', 'crossing_ref', 
            'crossing:island', 'crossing:markings', 'crossing:signals', 'crossing', 
            'cycleway:both:buffer', 'cycleway:both:lane', 'cycleway:both', 
            'cycleway:buffer', 'cycleway:lane', 'cycleway:left:buffer', 
            'cycleway:left:lane', 'cycleway:left:oneway', 'cycleway:left', 
            'cycleway:right:buffer', 'cycleway:right:lane', 'cycleway:right:oneway', 
            'cycleway:right', 'cycleway:surface', 'cycleway', 'description', 
            'designated_direction', 'designation', 'direction', 'disused', 
            'embedded_rails', 'emergency', 'entrance', 'exit', 'expressway', 
            'fee', 'flashing_lights', 'floating', 'foot', 'footway:surface', 
            'footway', 'highway:conditional', 'highway', 'incline', 'indoor', 
            'informal', 'junction', 'kerb', 'landing', 'lane_markings', 
            'lanes:backward', 'lanes:bus:backward', 'lanes:bus:forward',
            'lanes:conditional', 'lanes:forward', 'lanes', 'layer', 'level', 
            'light_rail', 'location', 'man_made', 'material', 'maxlength', 
            'maxspeed:advisory', 'maxspeed:bus', 'maxspeed:hgv', 'maxspeed:type', 
            'maxspeed:variable', 'maxspeed', 'motor_vehicle:conditional', 
            'motor_vehicle', 'motorcar', 'mtb:scale', 'name:en', 'name', 
            'natural', 'noexit', 'noname', 'official_name', 'oneway:bicycle', 
            'oneway:bus', 'oneway:conditional', 'oneway', 'opening_date', 
            'parking:both:orientation', 'parking:both', 'parking:condition:both:customers', 
            'parking:condition:both:maxstay', 'parking:condition:both:time_interval', 
            'parking:condition:both', 'parking:condition:left:maxstay', 
            'parking:condition:left:time_interval', 'parking:condition:left', 
            'parking:condition:right:maxstay', 'parking:condition:right:time_interval', 
            'parking:condition:right', 'parking:lane:both_1', 'parking:lane:both:parallel', 
            'parking:lane:both', 'parking:lane:left:parallel', 'parking:lane:left', 
            'parking:lane:right:parallel', 'parking:lane:right', 'parking:lane', 
            'parking:left:orientation', 'parking:left', 'parking:right:both', 
            'parking:right:orientation', 'parking:right', 'place', 'placement', 
            'protected', 'psv', 'public_transport', 'railway', 'ramp:bicycle', 
            'ramp:wheelchair', 'ramp', 'ruined', 'sac_scale', 'segregated', 
            'service', 'short_name', 'shoulder:right', 'shoulder', 'sidewalk:both:surface', 
            'sidewalk:both', 'sidewalk:left', 'sidewalk:right:surface', 
            'sidewalk:right', 'sidewalk', 'signal', 'stairs', 'start_date', 
            'step_count', 'subway', 'surface', 'tracktype', 'traffic_calming', 
            'traffic_island', 'traffic_signals:countdown', 'traffic_signals:sound', 
            'traffic_signals:vibration', 'traffic_signals', 'trail_visibility', 
            'trolley_wire', 'trolleybus', 'tunnel', 'turn:lanes:backward', 
            'turn:lanes:conditional', 'turn:lanes:forward', 'turn:lanes', 
            'turn', 'vehicle', 'was:bridge:movable', 'width:feet', 'width',
            # 'biking_permitted', 'biking_permitted_rule_num', 'biking_permitted_rule', 'biking_permitted_condition',
            # 'bike_lane_separation', 'bike_lane_separation_rule_num', 'bike_lane_separation_rule', 'bike_lane_separation_condition',
            # 'bike_lane_exist', 'bike_lane_exist_rule_num', 'bike_lane_exist_rule', 'bike_lane_exist_condition',
            # 'parking', 'parking_rule_num', 'parking_rule', 'parking_condition', 'width_parking',
            'speed', 'speed_rule_num', 'speed_rule', 'speed_condition',
            'lane_count', 'lane_source',
            'centerline', 'centerline_rule_num', 'centerline_rule', 'centerline_condition',
            'width_street', 'width_street_notes',
            # 'width_bikelane', 'width_bikelane_notes', 'width_bikelanebuffer', 'width_bikelanebuffer_notes',
            # 'bikelane_reach', 
            'street_narrow_wide',
            'ADT', 'ADT_rule_num', 'ADT_rule', 'ADT_condition',
            # 'LTS_biking_permitted', 'LTS_bike_lane_separation', 
            # 'LTS_mixed', 'LTS_bikelane_noparking', 'LTS_bikelane_yesparking', 
            'LTS', 'width_street_rule',
            #  'biking_permitted_left', 'biking_permitted_rule_left', 
            # 'bike_lane_separation_left', 'bike_lane_separation_rule_left', 'parking_left', 'parking_rule_left', 'width_parking_left', 
            # 'width_parking_rule_left', 'width_bikelanebuffer_left', 'width_bikelanebuffer_rule_left', 'width_bikelane_left', 
            # 'width_bikelane_rule_left', 'bikelane_reach_left', 'LTS_mixed_left', 'LTS_bikelane_noparking_left', 'LTS_bikelane_yesparking_left',
            # 'LTS_biking_permitted_left', 'LTS_bike_lane_separation_left', 'LTS_left', 'biking_permitted_right', 'biking_permitted_rule_right',
            # 'bike_lane_separation_right', 'bike_lane_separation_rule_right', 
            # 'parking_right', 'parking_rule_right', 'width_parking_right', 'width_parking_rule_right', 'width_bikelanebuffer_right', 
            # 'width_bikelanebuffer_rule_right', 'width_bikelane_right', 'width_bikelane_rule_right', 'bikelane_reach_right', 'LTS_mixed_right',
            # 'LTS_bikelane_noparking_right', 'LTS_bikelane_yesparking_right', 'LTS_biking_permitted_right', 'LTS_bike_lane_separation_right', 'LTS_right',
            
            'parse', 'zoom', 'bike_allowed_fwd', 'bike_lane_fwd', 'separation_fwd', 'parking_fwd', 
            'parking_width_fwd', 'buffer_fwd', 'buffer_rule_fwd', 'bike_width_fwd', 'bike_width_rule_fwd', 
            'bike_reach_fwd', 'LTS_mixed_fwd', 'LTS_bikelane_noparking_fwd', 'LTS_bikelane_yesparking_fwd', 
            'LTS_bike_access_fwd', 'LTS_fwd', 'bike_allowed_rev', 'bike_lane_rev', 'separation_rev', 
            'parking_rev', 'parking_width_rev', 'buffer_rev', 'buffer_rule_rev', 'bike_width_rev', 
            'bike_width_rule_rev', 'bike_reach_rev', 'LTS_mixed_rev', 'LTS_bikelane_noparking_rev', 
            'LTS_bikelane_yesparking_rev', 'LTS_bike_access_rev', 'LTS_rev',
            'LTS_separation_fwd', 'LTS_separation_rev'
            ]
    
    dtypeDict = {'u': 'Int64',
                 'v': 'Int64',
                 'key': 'Int32',
                #  'level': 'float32',
                 'level': 'object',
                 'osmid': 'Int64',
                #  'lanes': 'Int32',
                #  'lanes:forward': 'Int32',
                #  'lanes:backward': 'Int32',
                 'lanes': 'object',
                 'lanes:forward': 'object',
                 'lanes:backward': 'object',
                 'layer': 'Float32',
                 'oneway': 'bool',
                 'geometry': 'object',
                }
    
    dtypes = defaultdict(CategoricalDtype, dtypeDict)
    df = pd.read_csv(filepath, usecols=lambda x: x in loadCols, 
                    dtype=dtypes, 
                    keep_default_na=True, na_values="''",
                    low_memory=False)

    # convert to a geodataframe for plotting
    geodf = gpd.GeoDataFrame(
        df.loc[:, [c for c in df.columns if c != "geometry"]],
        geometry=gpd.GeoSeries.from_wkt(df["geometry"]),
        crs='wgs84') # projection from graph

    # Make some geo dataframes have the right index
    geoIndex = ['u','v','key']
    if set(geoIndex).issubset(geodf.columns):
        geodf.set_index(geoIndex, inplace=True)

    return geodf

def read_gdf_nodes_csv(filepath):

    dtypeDict = {'x': 'float64',
                 'y': 'float64',
                 'osmid': 'Int64',
                 'street_count': 'Int32',
                 'highway': 'category',
                 'ref': 'category',
                 'geometry': 'object',
                 'LTS': 'Int32',
                 'message': 'category',                 
                }
    
    df = pd.read_csv(filepath, dtype=dtypeDict, 
                     keep_default_na=True, na_values="''",
                     low_memory=False)

    # convert to a geodataframe for plotting
    geodf = gpd.GeoDataFrame(
        df.loc[:, [c for c in df.columns if c != "geometry"]],
        geometry=gpd.GeoSeries.from_wkt(df["geometry"]),
        crs='wgs84') # projection from graph

    return geodf

def lts_edges(region, gdf_edges):
    '''
    Calculate the LTS for all edges
    '''
    global OVERWRITE
    filepathAll = f"{dataFolder}/{region}_4_all_lts.csv"

    if os.path.exists(filepathAll) and (OVERWRITE is False):
        # load graph
        print(f"Loading LTS for {region}")
        all_lts = read_lts_csv(filepathAll)
        # print(f'{all_lts['LTS'].unique()=}')
    else:
        OVERWRITE = True

        # Load the configuration files to caluclate ratings
        rating_dict = lts.read_rating()
        tables = lts.read_tables()

        # Process features where side is more important than direction
        gdf_edges = lts.parking_present(gdf_edges, rating_dict)

        # Convert schema to focus on direction
        gdf_edges = lts.convert_both_tag(gdf_edges)

        # Process bike lanes
        gdf_edges = lts.parse_lanes(gdf_edges)

        # Process non-directional data
        gdf_edges = lts.get_prevailing_speed(gdf_edges, rating_dict)
        gdf_edges = lts.get_lanes(gdf_edges, default_lanes=2)
        gdf_edges = lts.get_centerlines(gdf_edges, rating_dict)

        gdf_edges = lts.width_ft(gdf_edges)
        
        gdf_edges = lts.define_narrow_wide(gdf_edges)
        gdf_edges = lts.define_adt(gdf_edges, rating_dict)

        gdf_edges = lts.LTS_separation(gdf_edges)

        lts.column_value_counts(gdf_edges) # Useful for debugging
        all_lts = lts.calculate_lts(gdf_edges, tables)

        gdf_edges = lts.define_zoom(gdf_edges, rating_dict)

        # print(f'{all_lts['LTS'].unique()=}')
        
        # print(f'Saving LTS for {region}')
        all_lts.to_csv(filepathAll)
        # https://geopandas.org/en/stable/docs/reference/api/geopandas.GeoDataFrame.to_file.html

    return all_lts


def lts_nodes(region, gdf_nodes, all_lts):
    '''
    Calculate node LTS.

    - An intersection without either was assigned the highest LTS of its intersecting roads.
    - Stop signs reduced an otherwise LTS2 intersection to LTS1.
    - A signalized intersection of two lowstress links was assigned LTS1.
    - Assigned LTS2 to signalized intersections where a low-stress (LTS1/ 2) link crosses a 
        high-stress (LTS3/4) link.
    '''
    global OVERWRITE
    filepath = f"{dataFolder}/{region}_6_gdf_nodes.csv"

    if os.path.exists(filepath) & (OVERWRITE is False):
        print(f'Loading {filepath}')
        gdf_nodes = read_gdf_nodes_csv(filepath)
        gdf_nodes.set_index('osmid', inplace=True)

    else:
        OVERWRITE = True
        gdf_nodes['highway'].value_counts()

        gdf_nodes['LTS'] = np.nan # make lts column
        gdf_nodes['message'] = '' # make message column

        for node in tqdm(gdf_nodes.index):
            # pylint: disable=bare-except
            try:
                edges = all_lts.loc[node]
            except Exception as _:
                #print("Node not found in edges: %s" %node)
                gdf_nodes.loc[node, 'message'] = "Node not found in edges"
                continue
            # pylint: enable=bare-except
            control = gdf_nodes.loc[node,'highway'] # if there is a traffic control
            max_lts = edges['LTS'].astype(float).dropna().max(skipna=True, numeric_only=True)
            if np.isnan(max_lts):
                max_lts = 0
            node_lts = int(max_lts) # set to max of intersecting roads
            message = "Node LTS is max intersecting LTS"
            if node_lts > 2:
                if control == 'traffic_signals':
                    node_lts = 2
                    message = "LTS 3-4 with traffic signals"
            elif node_lts <= 2:
                if control == 'traffic_signals' or control == 'stop':
                    node_lts = 1
                    message = "LTS 1-2 with traffic signals or stop"

            gdf_nodes.loc[node,'message'] = message
            gdf_nodes.loc[node,'LTS'] = node_lts # assign node lts

        gdf_nodes.to_csv(filepath)
        print(f'Saved LTS nodes for {region}')

    return gdf_nodes

def combine_data(fullRegion, regionList):

    def combine_all_lts(fullRegion, regionList):
        print('All LTS - 4')
        allLTSpathCombined = f'{dataFolder}/{fullRegion}_4_all_lts.csv'
        for region in regionList:
            print(f'\t{region}')
            allLTSpath = f'{dataFolder}/{region}_4_all_lts.csv'
            if 'allLTS' not in locals(): 
                # Don't concat an empty df anymore
                print(f'\t\tCreating `allLTS` from {region}')
                allLTS = read_lts_csv(allLTSpath)
            else:
                regionLTS = read_lts_csv(allLTSpath)
                print(f'\t\tBefore: {allLTS.shape=} | {regionLTS.shape=}')

                # Set the dtype of columns in regionLTS that are all NaN values to match allLTS. Prevents concatenation of empty columns affecting resulting dtype.
                regionLTSna = regionLTS.columns[regionLTS.isnull().all(0)]
                allLTSna = allLTS[regionLTS.columns[regionLTS.isnull().all(0)]].dtypes
                setDtypes = {r:a for r,a in zip(regionLTSna, allLTSna)}
                regionLTS = regionLTS.astype(setDtypes)

                allLTS = pd.concat([allLTS, regionLTS]) 

            print(f'\t\tAfter:  {allLTS.shape=}')
        allLTS.to_csv(allLTSpathCombined)

    def combine_gdf_nodes(fullRegion, regionList):
        print('GDF Nodes - 6')
        gdfNodesPathCombined = f'{dataFolder}/{fullRegion}_6_gdf_nodes.csv'
        gdfNodes = pd.DataFrame()
        for region in regionList:
            print(f'\t{region}')
            gdfNodesPath = f'{dataFolder}/{region}_6_gdf_nodes.csv'
            gdfNodes = pd.concat([gdfNodes, pd.read_csv(gdfNodesPath, index_col=0)])
        gdfNodes.to_csv(gdfNodesPathCombined)

    combine_all_lts(fullRegion, regionList)
    # combine_gdf_nodes(fullRegion, regionList)

# %% Run as Script
def main(region, key, value, rebuild=False):
    global OVERWRITE
    OVERWRITE = rebuild
    Path(dataFolder).mkdir(exist_ok=True)

    build_query(region, key, value)
    download_osm(region)
    extract_tags(region)
    _, gdfEdges = download_data(region)
    lts_edges(region, gdfEdges)
    # gdfNodes, gdfEdges = download_data(region)
    # all_lts = lts_edges(region, gdfEdges)
    # gdf_nodes = lts_nodes(region, gdfNodes, all_lts) # Not using this yet/atm.

if __name__ == '__main__':
    cities = [
        ['Boston', 'wikipedia', 'en:Boston'],
        # ['Cambridge', 'wikipedia', 'en:Cambridge, Massachusetts'],
        # ['Somerville', 'wikipedia', 'en:Somerville, Massachusetts'],
        # ['Brookline', 'wikipedia', 'en:Brookline, Massachusetts'],
        # ['Chelsea', 'wikipedia', 'en:Chelsea, Massachusetts']
        # ['Everett', 'wikipedia', 'en:Everett, Massachusetts'],
        # ['Milton', 'wikipedia', 'en:Milton, Massachusetts'],
        # ['Newton', 'wikipedia', 'en:Newton, Massachusetts'],
        # ['Watertown', 'wikipedia', 'en:Watertown, Massachusetts']
    ]
    for city in cities:
        main(*city, True)
