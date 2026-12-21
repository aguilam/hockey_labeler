import polars as pl

DETECTION_SCHEMA: pl.Schema = pl.Schema({
    "detection_id": pl.String,
    "class": pl.String,
    "class_id": pl.Int64,
    "confidence": pl.Float64,
    "frame_offset": pl.Int64,
    "time_offset": pl.Float64,
    "x": pl.Float64,
    "y": pl.Float64,
    "width": pl.Int64,
    "height": pl.Int64,
    "x_min": pl.Float64,  
    "y_min": pl.Float64,
    "x_max": pl.Float64,
    "y_max": pl.Float64,
})

TRACKED_SCHEMA: pl.Schema = pl.Schema({**DETECTION_SCHEMA, "track_id": pl.Int64()})

PLAYERS_SCHEMA: pl.Schema = pl.Schema({**TRACKED_SCHEMA, "player_team": pl.Int8()})

SEGMENTED_SCHEMA: pl.Schema = pl.Schema({
    **PLAYERS_SCHEMA,
    "mask_points": pl.List(pl.List(pl.List(pl.Int64))),    
})
RAW_RECORD_SCHEMA: pl.Schema = pl.Schema({
    "x": pl.Float64, "y": pl.Float64,
    "width": pl.Float64, "height": pl.Float64,
    "confidence": pl.Float64, "class": pl.String,
    "class_id": pl.Int64, "detection_id": pl.String,
    "frame_offset": pl.Int64, "time_offset": pl.Float64,
})

TRAJECTORIES_SCHEMA: pl.Schema = pl.Schema({
    "frame_offset": pl.Int64, 
    "x": pl.Float64, 
    "y": pl.Float64, 
    "track_id": pl.Int64, 
    "conf": pl.Float64, 
    "detection_id": pl.String
})