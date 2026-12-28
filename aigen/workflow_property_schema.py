from aigen.workflow_graph import NodeKind, WorkflowNode


# Primary fields reflect each node's task. Remaining model fields stay editable
# in Advanced; backend relevance is independently owned by the inspector.
_POSTPROCESS_FIELDS = ('model', 'sizing', 'long_side', 'scale', 'cell_size', 'mode', 'force_step',
                       'outline', 'transparency', 'seed_mode', 'seed')

PRIMARY_FIELDS = {
    NodeKind.RESIZE: ('mode', 'width', 'height'),
    NodeKind.COLOR_TRANSFER: ('sigma', 'strength'),
    NodeKind.ALPHA_THRESHOLD: ('threshold',),
    NodeKind.REMOVE_BACKGROUND: ('tolerance', 'enclosed'),
    NodeKind.PALETTE_REDUCTION: ('colors',),
    NodeKind.IMAGE_SOURCE: ('mode', 'path', 'filter'),
    NodeKind.IMAGE_EXPORT: ('path', 'filename', 'format', 'replace'),
    NodeKind.VIDEO_SOURCE: ('path',),
    NodeKind.AUDIO_SOURCE: ('path', 'stream_index'),
    NodeKind.REFERENCE_PACK: ('path',),
    NodeKind.LORA_SOURCE: ('path', 'weight'),
    NodeKind.IMAGE_EDIT: ('backend', 'prompt', 'seed_mode', 'seed', 'aspect_ratio', 'width', 'height', 'strength'),
    NodeKind.CHARACTER_EDIT: ('backend', 'prompt', 'seed_mode', 'seed', 'candidates', 'aspect_ratio', 'width', 'height', 'pose_mode'),
    NodeKind.CHARACTER_REFINE: ('backend', 'prompt', 'seed_mode', 'seed', 'strength', 'candidates', 'max_side'),
    NodeKind.SAM_SEGMENT: ('engine', 'prompt_mode', 'box', 'positive_points', 'negative_points', 'mask_candidate'),
    NodeKind.BIND_MASK: (),
    NodeKind.IMAGE_SELECTION: (),
    NodeKind.IMAGE_COLLECTION: (),
    NodeKind.IMAGE_POSTPROCESS: _POSTPROCESS_FIELDS,
    NodeKind.FRAME_POSTPROCESS: _POSTPROCESS_FIELDS,
    NodeKind.ANIMEGEN_I2V: ('prompt', 'seed_mode', 'seed', 'frames', 'fps', 'keyframe_fit'),
    NodeKind.LTX23: ('prompt', 'negative_prompt', 'seed_mode', 'seed', 'frames', 'fps', 'resolution', 'keyframe_fit'),
    NodeKind.HUNYUAN_I2V: ('prompt', 'seed_mode', 'seed', 'frames'),
    NodeKind.POSITIONED_KEYFRAME: ('frame',),
    NodeKind.VIDEO_CONTACT_SHEET: (),
    NodeKind.EXTRACT_VIDEO_FRAMES: (),
    NodeKind.IMAGES_TO_FRAMES: ('fps',),
    NodeKind.INSPECT_SPRITE_SHEET: ('threshold', 'min_area', 'margin'),
    NodeKind.SPLIT_SPRITE_SHEET: ('mode', 'columns', 'rows', 'areas', 'count', 'fps', 'room', 'threshold', 'min_area'),
    NodeKind.FIT_FRAMES: ('width', 'height', 'anchor', 'floor', 'resample', 'padding'),
    NodeKind.PACK_SPRITE_SHEET: ('columns', 'margin', 'spacing'),
    NodeKind.INSPECT_FRAMES: ('columns', 'tile_size', 'threshold', 'base_rows', 'min_area'),
    NodeKind.COMPARE_FRAMES: ('pairing', 'view', 'columns', 'tile_size', 'tolerance'),
    NodeKind.CHECK_FOOTING: ('speed', 'fps', 'base_rows'),
    NodeKind.COMPARE_ANIMATIONS: ('names', 'width', 'scale', 'colors', 'pivot'),
    NodeKind.COMPARISON_GRID: ('row_labels', 'column_labels', 'scale', 'pivot'),
    NodeKind.SPRITE_LINEUP: ('width', 'height', 'display_width', 'display_height', 'reference_height',
                             'heights', 'unit', 'names', 'caption', 'guides', 'baseline'),
    NodeKind.ANIMATION_GRID: ('columns', 'spacing', 'background'),
    NodeKind.SCALE_FRAMES: ('factor', 'pixel_aspect', 'mirror', 'keep_pivot', 'pivot', 'sharpen', 'threshold'),
    NodeKind.CUT_OUT_FRAMES: ('grow', 'min_area'),
    NodeKind.TURN_FRAMES: ('turns',),
    NodeKind.NUDGE_FRAMES: ('offsets', 'pivot'),
    NodeKind.MATCH_FRAME_COLORS: ('strength', 'measure', 'frames'),
    NodeKind.MAKE_PALETTE: ('colors', 'bits'),
    NodeKind.APPLY_PALETTE: (),
    NodeKind.OVERLAY_PART: ('placements', 'factor', 'sharpen', 'pivot'),
    NodeKind.TRIM_FRAMES: ('pivot', 'together'),
    NodeKind.PICK_FRAMES: ('frames',),
    NodeKind.TIME_FRAMES: ('fps', 'holds', 'repeat'),
    NodeKind.EXPORT_FRAMES: ('path', 'filename', 'first', 'replace', 'max_width', 'max_height'),
    NodeKind.EXPORT_GIF: ('path', 'filename', 'scale', 'background', 'plays', 'replace'),
    NodeKind.ASSEMBLE_VIDEO: ('audio_policy', 'background'),
}


def primary_fields(node: WorkflowNode, available: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(name for name in PRIMARY_FIELDS[node.kind] if name in available)
