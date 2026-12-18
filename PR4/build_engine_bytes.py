from pathlib import Path
import ast,json
import torch
import tensorrt as trt
import onnx

root=Path(__file__).resolve().parent
src=root/'runs/the_north_face/weights/best.onnx'
dst=src.with_suffix('.engine')
torch.cuda.init()
logger=trt.Logger(trt.Logger.WARNING)
builder=trt.Builder(logger)
network=builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser=trt.OnnxParser(network,logger)
if not parser.parse(src.read_bytes()):
    raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
config=builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
if builder.platform_has_fast_fp16:
    config.set_flag(trt.BuilderFlag.FP16)
engine=builder.build_serialized_network(network,config)
if engine is None:raise RuntimeError('TensorRT build failed')
model=onnx.load_model_from_string(src.read_bytes())
metadata={}
for item in model.metadata_props:
    try:metadata[item.key]=ast.literal_eval(item.value)
    except (ValueError,SyntaxError):metadata[item.key]=item.value
metadata.update(batch=1,task='detect',stride=32,names={0:'the_north_face_logo'},imgsz=[640,640])
meta=json.dumps(metadata).encode()
with dst.open('wb') as f:
    f.write(len(meta).to_bytes(4,'little',signed=True));f.write(meta);f.write(bytes(engine))
print('Saved',dst)
