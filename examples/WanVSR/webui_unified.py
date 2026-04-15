import sys
import os
import re
import math
import glob
import subprocess
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import gradio as gr
import torch
import numpy as np
import torch.nn.functional as F
from PIL import Image
import imageio
from tqdm import tqdm
from einops import rearrange

from diffsynth import ModelManager, FlashVSRFullPipeline
from utils.utils import Causal_LQ4x_Proj
import diffsynth.models.wan_video_vae



def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'([0-9]+)', os.path.basename(name))]

def list_images_natural(folder: str):
    exts = ('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG')
    fs = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(exts)]
    fs.sort(key=natural_key)
    return fs

def is_video(path): 
    return os.path.isfile(path) and path.lower().endswith(('.mp4','.mov','.avi','.mkv'))

def tensor2video(frames: torch.Tensor, return_tensor=False):
    # This function is named tensor2video but can convert a sequence of image tensors
    # frames: C T H W or T H W C
    if frames.ndim == 4 and frames.shape[0] == 3: # C T H W -> T H W C
        frames = rearrange(frames, "C T H W -> T H W C")
    elif frames.ndim == 4 and frames.shape[3] == 3: # T H W C
        pass
    elif frames.ndim == 3 and frames.shape[2] == 3: # H W C (single image)
        frames = frames.unsqueeze(0) # 1 H W C
    else:
        raise ValueError(f"Unsupported frames shape: {frames.shape}")

    frames_float = (frames.float() + 1) / 2.0 # Scale to [0, 1]
    if return_tensor:
        return frames_float # Return tensor in [0, 1] range
    
    frames_np = (frames_float * 255).clip(0, 255).cpu().numpy().astype(np.uint8)
    frames_pil = [Image.fromarray(frame) for frame in frames_np]
    return frames_pil

def save_video(frames, save_path, fps=30, quality=5, audio_path=None):
    if audio_path and is_video(audio_path):
        temp_path = save_path.replace(".mp4", "_no_audio.mp4")
        w = imageio.get_writer(temp_path, fps=fps, quality=quality)
        for f in tqdm(frames, desc=f"Saving {os.path.basename(temp_path)}"):
            w.append_data(np.array(f))
        w.close()
        
        print(f"Merging audio from {audio_path} to {save_path}")
        cmd = [
            'ffmpeg', '-y',
            '-i', temp_path,
            '-i', audio_path,
            '-c:v', 'copy',
            '-c:a', 'aac',
            '-map', '0:v:0',
            '-map', '1:a:0?',
            '-shortest',
            save_path
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            if os.path.exists(save_path):
                os.remove(temp_path)
            else:
                os.rename(temp_path, save_path)
        except subprocess.CalledProcessError as e:
            print(f"FFmpeg failed: {e.stderr.decode()}")
            if os.path.exists(temp_path):
                os.rename(temp_path, save_path)
    else:
        w = imageio.get_writer(save_path, fps=fps, quality=quality)
        for f in tqdm(frames, desc=f"Saving {os.path.basename(save_path)}"):
            w.append_data(np.array(f))
        w.close()

def save_image_sequence(frames, save_path):
    if not frames:
        return
    output_dir = os.path.dirname(save_path)
    base_name = os.path.basename(save_path).split('.')[0]
    os.makedirs(output_dir, exist_ok=True)
    for i, img in enumerate(frames):
        img_path = os.path.join(output_dir, f"{base_name}_{i:04d}.png")
        img.save(img_path)
    print(f"Saved image sequence to {output_dir}/{base_name}_****.png")

def prepare_image_input_tensor(image_path: str, scale: int = 4, dtype=torch.bfloat16, device='cuda'):
    img = Image.open(image_path).convert('RGB')
    w0, h0 = img.size

    print(f"[{os.path.basename(image_path)}] Original Resolution: {w0}x{h0}")

    sW, sH, tW, tH = compute_scaled_and_target_dims(w0, h0, scale=scale, multiple=128)
    print(f"[{os.path.basename(image_path)}] Scaled Resolution (x{scale}): {sW}x{sH} -> Target (128-multiple): {tW}x{tH}")

    img_out = upscale_then_center_crop(img, scale=scale, tW=tW, tH=tH)
    frame_tensor = pil_to_tensor_neg1_1(img_out, dtype, device)
    
    # For single image, treat as a sequence of 1 frame for pipeline compatibility
    # Add 4 dummy frames to satisfy largest_8n1_leq(N + 4)
    # The actual processing will only care about the single real frame.
    num_frames = 1
    num_frames_padded = largest_8n1_leq(num_frames + 4) # This will typically be 5 if num_frames is 1
    
    # Pad the single frame to num_frames_padded
    frames = [frame_tensor] * num_frames_padded
    vid = torch.stack(frames, 0).permute(1,0,2,3).unsqueeze(0)   # 1 C F H W
    return vid, tH, tW, num_frames_padded


def prepare_image_directory_tensors(folder_path: str, scale: int = 4, dtype=torch.bfloat16, device='cuda'):
    paths0 = list_images_natural(folder_path)
    if not paths0:
        raise FileNotFoundError(f"No images found in {folder_path}")
    
    first_img = Image.open(paths0[0]).convert('RGB')
    w0, h0 = first_img.size

    print(f"[{os.path.basename(folder_path)}] Original Resolution: {w0}x{h0} | Num Images: {len(paths0)}")

    sW, sH, tW, tH = compute_scaled_and_target_dims(w0, h0, scale=scale, multiple=128)
    print(f"[{os.path.basename(folder_path)}] Scaled Resolution (x{scale}): {sW}x{sH} -> Target (128-multiple): {tW}x{tH}")

    num_original_frames = len(paths0)
    num_frames_padded = largest_8n1_leq(num_original_frames + 4)
    if num_frames_padded == 0:
        raise RuntimeError(f"Not enough frames after padding in {folder_path}. Got {num_original_frames + 4}.")
    
    # Pad the sequence to num_frames_padded
    frames_tensors = []
    for i in range(num_frames_padded):
        idx = min(i, num_original_frames - 1)
        img = Image.open(paths0[idx]).convert('RGB')
        img_out = upscale_then_center_crop(img, scale=scale, tW=tW, tH=tH)
        frames_tensors.append(pil_to_tensor_neg1_1(img_out, dtype, device))

    vid = torch.stack(frames_tensors, 0).permute(1,0,2,3).unsqueeze(0)   # 1 C F H W
    return vid, tH, tW, num_frames_padded, num_original_frames


def pil_to_tensor_neg1_1(img: Image.Image, dtype=torch.bfloat16, device='cuda'):
    t = torch.from_numpy(np.asarray(img, np.uint8)).to(device=device, dtype=torch.float32)  # HWC
    t = t.permute(2,0,1) / 255.0 * 2.0 - 1.0                                              # CHW in [-1,1]
    return t.to(dtype)

def compute_scaled_and_target_dims(w0: int, h0: int, scale: int = 4, multiple: int = 128):
    if w0 <= 0 or h0 <= 0:
        raise ValueError("invalid original size")

    sW, sH = w0 * scale, h0 * scale
    tW = max(multiple, (sW // multiple) * multiple)
    tH = max(multiple, (sH // multiple) * multiple)
    return sW, sH, tW, tH

def upscale_then_center_crop(img: Image.Image, scale: int, tW: int, tH: int) -> Image.Image:
    w0, h0 = img.size
    sW, sH = w0 * scale, h0 * scale
    # 先放大
    up = img.resize((sW, sH), Image.BICUBIC)
    # 中心裁剪
    l = max(0, (sW - tW) // 2); t = max(0, (sH - tH) // 2)
    return up.crop((l, t, l + tW, t + tH))
    
def largest_8n1_leq(n):  # 8n+1
    return 0 if n < 1 else ((n - 1)//8)*8 + 1

def prepare_input_tensor(path: str, scale: int = 4, dtype=torch.bfloat16, device='cuda'):
    rdr = imageio.get_reader(path)
    first = Image.fromarray(rdr.get_data(0)).convert('RGB')
    w0, h0 = first.size

    meta = {}
    try:
        meta = rdr.get_meta_data()
    except Exception:
        pass
    fps_val = meta.get('fps', 30)
    fps = int(round(fps_val)) if isinstance(fps_val, (int, float)) else 30

    def count_frames(r):
        try:
            nf = meta.get('nframes', None)
            if isinstance(nf, int) and nf > 0:
                return nf
        except Exception:
            pass
        try:
            return r.count_frames()
        except Exception:
            n = 0
            try:
                while True:
                    r.get_data(n); n += 1
            except Exception:
                return n

    total = count_frames(rdr)
    if total <= 0:
        rdr.close()
        raise RuntimeError(f"Cannot read frames from {path}")

    print(f"[{os.path.basename(path)}] Original Resolution: {w0}x{h0} | Original Frames: {total} | FPS: {fps}")

    sW, sH, tW, tH = compute_scaled_and_target_dims(w0, h0, scale=scale, multiple=128)
    print(f"[{os.path.basename(path)}] Scaled Resolution (x{scale}): {sW}x{sH} -> Target (128-multiple): {tW}x{tH}")

    idx = list(range(total)) + [total - 1] * 4
    F = largest_8n1_leq(len(idx))
    if F == 0:
        rdr.close()
        raise RuntimeError(f"Not enough frames after padding in {path}. Got {len(idx)}.")
    idx = idx[:F]
    print(f"[{os.path.basename(path)}] Target Frames (8n-3): {F-4}")

    frames = []
    try:
        for i in idx:
            img = Image.fromarray(rdr.get_data(i)).convert('RGB')
            img_out = upscale_then_center_crop(img, scale=scale, tW=tW, tH=tH)
            frames.append(pil_to_tensor_neg1_1(img_out, dtype, device))
    finally:
        try:
            rdr.close()
        except Exception:
            pass

    vid = torch.stack(frames, 0).permute(1,0,2,3).unsqueeze(0)   # 1 C F H W
    return vid, tH, tW, F, fps

def init_pipeline(num_persistent_param_in_dit):
    mm = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "FlashVSR-v1.1")
    mm.load_models([
        os.path.join(model_path, "diffusion_pytorch_model_streaming_dmd.safetensors"),
        os.path.join(model_path, "Wan2.1_VAE.pth"),
    ])
    pipe = FlashVSRFullPipeline.from_model_manager(mm, device="cuda")
    pipe.denoising_model().LQ_proj_in = Causal_LQ4x_Proj(in_dim=3, out_dim=1536, layer_num=1).to("cuda", dtype=torch.bfloat16)
    LQ_proj_in_path = os.path.join(model_path, "LQ_proj_in.ckpt")
    if os.path.exists(LQ_proj_in_path):
        pipe.denoising_model().LQ_proj_in.load_state_dict(torch.load(LQ_proj_in_path, map_location="cpu"), strict=True)

    pipe.denoising_model().LQ_proj_in.to('cuda')
    pipe.vae.model.encoder = None
    pipe.vae.model.conv1 = None
    pipe.to('cuda'); pipe.enable_vram_management(num_persistent_param_in_dit=num_persistent_param_in_dit)
    pipe.init_cross_kv(); pipe.load_models_to_device(["dit","vae"])
    return pipe

import math
def calculate_tile_coords(height, width, tile_size, overlap):
    coords = []
    stride = tile_size - overlap
    num_rows, num_cols = math.ceil((height - overlap) / stride), math.ceil((width - overlap) / stride)
    for r in range(num_rows):
        for c in range(num_cols):
            y1, x1 = r * stride, c * stride
            y2, x2 = min(y1 + tile_size, height), min(x1 + tile_size, width)
            if y2 - y1 < tile_size: y1 = max(0, y2 - tile_size)
            if x2 - x1 < tile_size: x1 = max(0, x2 - tile_size)
            coords.append((x1, y1, x2, y2))
    return coords

def create_feather_mask(size, overlap):
    H, W = size
    mask = torch.ones(1, 1, H, W)
    ramp = torch.linspace(0, 1, overlap)
    mask[:, :, :, :overlap] = torch.minimum(mask[:, :, :, :overlap], ramp.view(1, 1, 1, -1))
    mask[:, :, :, -overlap:] = torch.minimum(mask[:, :, :, -overlap:], ramp.flip(0).view(1, 1, 1, -1))
    mask[:, :, :overlap, :] = torch.minimum(mask[:, :, :overlap, :], ramp.view(1, 1, -1, 1))
    mask[:, :, -overlap:, :] = torch.minimum(mask[:, :, -overlap:, :], ramp.flip(0).view(1, 1, -1, 1))
    return mask

def stitch_video_tiles(
    tile_paths, 
    tile_coords, 
    final_dims, 
    scale, 
    overlap, 
    output_path, 
    fps, 
    quality, 
    cleanup=True,
    chunk_size=40
):
    if not tile_paths:
        return
    
    final_W, final_H = final_dims
    
    readers = [imageio.get_reader(p) for p in tile_paths]
    
    try:
        num_frames = readers[0].count_frames()
        if num_frames is None or num_frames <= 0:
            num_frames = len([_ for _ in readers[0]])
            for r in readers: r.close()
            readers = [imageio.get_reader(p) for p in tile_paths]
            
        with imageio.get_writer(output_path, fps=fps, quality=quality) as writer:
            for start_frame in tqdm(range(0, num_frames, chunk_size), desc="[FlashVSR] Stitching Chunks"):
                end_frame = min(start_frame + chunk_size, num_frames)
                current_chunk_size = end_frame - start_frame
                chunk_canvas = np.zeros((current_chunk_size, final_H, final_W, 3), dtype=np.float32)
                weight_canvas = np.zeros_like(chunk_canvas, dtype=np.float32)
                
                for i, reader in enumerate(readers):
                    try:
                        tile_chunk_frames = [
                            frame.astype(np.float32) / 255.0 
                            for idx, frame in enumerate(reader.iter_data()) 
                            if start_frame <= idx < end_frame
                        ]
                        tile_chunk_np = np.stack(tile_chunk_frames, axis=0)
                    except Exception as e:
                        continue
                    
                    if tile_chunk_np.shape[0] != current_chunk_size:
                        continue
                    
                    tile_H, tile_W, _ = tile_chunk_np.shape[1:]
                    ramp = np.linspace(0, 1, overlap * scale, dtype=np.float32)
                    mask = np.ones((tile_H, tile_W, 1), dtype=np.float32)
                    mask[:, :overlap*scale, :] *= ramp[np.newaxis, :, np.newaxis]
                    mask[:, -overlap*scale:, :] *= np.flip(ramp)[np.newaxis, :, np.newaxis]
                    mask[:overlap*scale, :, :] *= ramp[:, np.newaxis, np.newaxis]
                    mask[-overlap*scale:, :, :] *= np.flip(ramp)[:, np.newaxis, np.newaxis]
                    mask_4d = mask[np.newaxis, :, :, :]
                    
                    x1_orig, y1_orig, _, _ = tile_coords[i]
                    out_y1, out_x1 = y1_orig * scale, x1_orig * scale
                    out_y2, out_x2 = out_y1 + tile_H, out_x1 + tile_W
                    
                    chunk_canvas[:, out_y1:out_y2, out_x1:out_x2, :] += tile_chunk_np * mask_4d
                    weight_canvas[:, out_y1:out_y2, out_x1:out_x2, :] += mask_4d
                    
                weight_canvas[weight_canvas == 0] = 1.0
                stitched_chunk = chunk_canvas / weight_canvas
                
                for frame_idx_in_chunk in range(current_chunk_size):
                    frame_uint8 = (np.clip(stitched_chunk[frame_idx_in_chunk], 0, 1) * 255).astype(np.uint8)
                    writer.append_data(frame_uint8)
                    
    finally:
        for reader in readers:
            reader.close()
            
    if cleanup:
        for path in tile_paths:
            try:
                os.remove(path)
            except OSError as e:
                pass

def prepare_input_tensor_for_tile(image_tensor: torch.Tensor, device, scale: int = 4, dtype=torch.bfloat16):
    N0, h0, w0, _ = image_tensor.shape
    multiple = 128
    sW, sH, tW, tH = w0 * scale, h0 * scale, max(multiple, (w0 * scale // multiple) * multiple), max(multiple, (h0 * scale // multiple) * multiple)
    num_frames_padded = largest_8n1_leq(N0 + 4)
    if num_frames_padded == 0: raise RuntimeError(f"Not enough frames. Got {N0 + 4}.")

    frames = []
    for i in range(num_frames_padded):
        frame_idx = min(i, N0 - 1)
        frame_slice = image_tensor[frame_idx].to(device)
        tensor_bchw = frame_slice.permute(2, 0, 1).unsqueeze(0)
        upscaled_tensor = F.interpolate(tensor_bchw, size=(h0 * scale, w0 * scale), mode='bicubic', align_corners=False)
        l, t = max(0, (w0 * scale - tW) // 2), max(0, (h0 * scale - tH) // 2)
        cropped_tensor = upscaled_tensor[:, :, t:t + tH, l:l + tW]
        tensor_out = (cropped_tensor.squeeze(0) * 2.0 - 1.0).to('cpu').to(dtype)
        frames.append(tensor_out)
    vid_stacked = torch.stack(frames, 0)
    vid_final = vid_stacked.permute(1, 0, 2, 3).unsqueeze(0)
    clean_vram()
    return vid_final, tH, tW, num_frames_padded

def run_image_inference(image_input_path, scale, tiled, tile_size_h, tile_size_w, tile_stride_h, tile_stride_w, num_persistent_param_in_dit, dit_tile_size, dit_tile_overlap, num_inference_steps_val):
    pipe = init_pipeline(num_persistent_param_in_dit)
    dtype, device = torch.bfloat16, 'cuda'

    # Determine if input is a directory or a single image file
    is_sequence = False
    F_original = 1
    if os.path.isdir(image_input_path):
        LQ, th, tw, F_padded, F_original = prepare_image_directory_tensors(image_input_path, scale=scale, dtype=dtype, device=device)
        is_sequence = True
    elif os.path.isfile(image_input_path) and image_input_path.lower().endswith(('.png', '.jpg', '.jpeg')):
        LQ, th, tw, F_padded = prepare_image_input_tensor(image_input_path, scale=scale, dtype=dtype, device=device)
        is_sequence = False
    else:
        raise gr.Error(f"Unsupported input type for image upscaling: {image_input_path}. Please provide an image file or a directory of images.")
    
    LQ = LQ.to(device)

    # Use a generic output directory for images
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.basename(image_input_path).split('.')[0]
    if is_sequence:
        output_base_path = os.path.join(output_dir, f"{base_name}_images_{scale}x")
    else:
        output_base_path = os.path.join(output_dir, f"{base_name}_{scale}x.png")

    # If DiT tiling is enabled
    # Always tile DiT for image upscale, as this is the image branch from webui_image.py
    N, C, _, H_in, W_in = LQ.shape # LQ is 1 C F H_in W_in
    frames_NCHW = LQ.squeeze(0).permute(1,0,2,3) # F C H_in W_in
    
    # Calculate tile coords for the input low-res image
    # Using H_in and W_in here since that's what the DiT processes
    tile_coords = calculate_tile_coords(H_in, W_in, dit_tile_size, dit_tile_overlap)
    
    # Placeholder for final high-res output
    final_output_canvas = torch.zeros((F_original, H_in * scale, W_in * scale, 3), dtype=torch.float32, device=device)
    weight_sum_canvas = torch.zeros_like(final_output_canvas, dtype=torch.float32, device=device)
    
    print(f"[FlashVSR] Processing {len(tile_coords)} tiles for image(s)...")

    for i, (x1, y1, x2, y2) in enumerate(tqdm(tile_coords, desc="[FlashVSR] Processing tiles")):
        # Extract tile from the input LQ frames
        input_tile_frames_NCHW = frames_NCHW[:, :, y1:y2, x1:x2] # F C H_tile W_tile
        
        # Pad tile frames for pipeline (1 C F H W)
        num_tile_frames_padded = largest_8n1_leq(input_tile_frames_NCHW.shape[0] + 4)
        padded_tile_frames_NCHW = torch.cat([
            input_tile_frames_NCHW, 
            input_tile_frames_NCHW[-1:].repeat(num_tile_frames_padded - input_tile_frames_NCHW.shape[0], 1, 1, 1)
        ], dim=0) # PADDED_F C H_tile W_tile

        LQ_tile = padded_tile_frames_NCHW.permute(1,0,2,3).unsqueeze(0).to(device) # 1 C PADDED_F H_tile W_tile

        output_tile_gpu = pipe(
            prompt="", negative_prompt="", cfg_scale=1.0, num_inference_steps=num_inference_steps_val, seed=0,
            tiled=tiled,
            tile_size=(tile_size_h, tile_size_w),
            tile_stride=(tile_stride_h, tile_stride_w),
            LQ_video=LQ_tile, num_frames=num_tile_frames_padded, height=input_tile_frames_NCHW.shape[2], width=input_tile_frames_NCHW.shape[3], is_full_block=False, if_buffer=True,
            topk_ratio=2.0*768*1280/(input_tile_frames_NCHW.shape[2]*input_tile_frames_NCHW.shape[3]), 
            kv_ratio=3.0,
            local_range=11,
            color_fix = True,
        )
        
        # Get tensor output in [0, 1] range, and take only the original number of frames
        processed_tile_cpu_tensor = tensor2video(output_tile_gpu, return_tensor=True).cpu() # T H W C, [0, 1]
        processed_tile_cpu_tensor = processed_tile_cpu_tensor[-F_original:].to(device) # F_original H_out W_out C, [0, 1]
        
        # Create mask for blending
        mask = create_feather_mask((processed_tile_cpu_tensor.shape[1], processed_tile_cpu_tensor.shape[2]), dit_tile_overlap * scale).permute(0, 2, 3, 1).to(device) # 1 H W C
        mask_expanded = mask.repeat(processed_tile_cpu_tensor.shape[0], 1, 1, 1) # F_original H W C
        
        x1_s, y1_s = x1 * scale, y1 * scale
        x2_s, y2_s = x1_s + processed_tile_cpu_tensor.shape[2], y1_s + processed_tile_cpu_tensor.shape[1]
        
        final_output_canvas[:, y1_s:y2_s, x1_s:x2_s, :] += processed_tile_cpu_tensor * mask_expanded
        weight_sum_canvas[:, y1_s:y2_s, x1_s:x2_s, :] += mask_expanded
        
        del LQ_tile, output_tile_gpu, input_tile_frames_NCHW, padded_tile_frames_NCHW; clean_vram()
        
    weight_sum_canvas[weight_sum_canvas == 0] = 1.0
    output_frames_tensor = final_output_canvas / weight_sum_canvas # F_original H_out W_out C, [0, 1]
    
    # Convert the final accumulated tensor to PIL Images
    output_frames = (output_frames_tensor * 255).clip(0, 255).cpu().numpy().astype(np.uint8)
    output_frames_pil = [Image.fromarray(frame) for frame in output_frames]

    del pipe
    clean_vram()
    
    if is_sequence:
        save_image_sequence(output_frames_pil, output_base_path)
        # For Gradio output, return the path to the directory for Gallery component
        return glob.glob(os.path.join(output_base_path, "*.png"))
    else:
        output_frames_pil[0].save(output_base_path)
        return output_base_path

def prepare_tensors(path: str, dtype=torch.bfloat16):
    if os.path.isdir(path):
        paths0 = list_images_natural(path)
        if not paths0: raise FileNotFoundError(f"No images in {path}")
        with Image.open(paths0[0]) as _img0: w0, h0 = _img0.size
        frames = [torch.from_numpy(np.array(Image.open(p).convert('RGB')).astype(np.float32) / 255.0).to(dtype) for p in tqdm(paths0, desc="Loading images")]
        return torch.stack(frames, 0), 30
    if is_video(path):
        with imageio.get_reader(path) as rdr:
            meta = rdr.get_meta_data()
            fps = meta.get('fps', 30)
            frames = [torch.from_numpy(frame_data.astype(np.float32) / 255.0).to(dtype) for frame_data in tqdm(rdr, desc="Loading video frames")]
        return torch.stack(frames, 0), fps
    raise ValueError(f"Unsupported input: {path}")



def prepare_input_tensor_for_tile(image_tensor: torch.Tensor, device, scale: int = 4, dtype=torch.bfloat16):
    N0, h0, w0, _ = image_tensor.shape
    multiple = 128
    sW, sH, tW, tH = w0 * scale, h0 * scale, max(multiple, (w0 * scale // multiple) * multiple), max(multiple, (h0 * scale // multiple) * multiple)
    num_frames_padded = largest_8n1_leq(N0 + 4)
    if num_frames_padded == 0: raise RuntimeError(f"Not enough frames. Got {N0 + 4}.")

    frames = []
    for i in range(num_frames_padded):
        frame_idx = min(i, N0 - 1)
        frame_slice = image_tensor[frame_idx].to(device)
        tensor_bchw = frame_slice.permute(2, 0, 1).unsqueeze(0)
        upscaled_tensor = F.interpolate(tensor_bchw, size=(h0 * scale, w0 * scale), mode='bicubic', align_corners=False)
        l, t = max(0, (w0 * scale - tW) // 2), max(0, (h0 * scale - tH) // 2)
        cropped_tensor = upscaled_tensor[:, :, t:t + tH, l:l + tW]
        tensor_out = (cropped_tensor.squeeze(0) * 2.0 - 1.0).to('cpu').to(dtype)
        frames.append(tensor_out)
    vid_stacked = torch.stack(frames, 0)
    vid_final = vid_stacked.permute(1, 0, 2, 3).unsqueeze(0)
    clean_vram()
    return vid_final, tH, tW, num_frames_padded

def run_inference(video_path, scale, tiled, tile_size_h, tile_size_w, tile_stride_h, tile_stride_w, num_persistent_param_in_dit, tiled_dit, dit_tile_size, dit_tile_overlap, num_inference_steps_val):
    
    pipe = init_pipeline(num_persistent_param_in_dit)
    
    dtype, device = torch.bfloat16, 'cuda'
    
    if tiled_dit:
        frames, original_fps = prepare_tensors(video_path, dtype=dtype)
        N, H, W, C = frames.shape
        tile_coords = calculate_tile_coords(H, W, dit_tile_size, dit_tile_overlap)
        
        num_aligned_frames = largest_8n1_leq(N + 4) - 4
        final_output_canvas, weight_sum_canvas = torch.zeros((num_aligned_frames, H*scale, W*scale, C), dtype=torch.float32), torch.zeros((num_aligned_frames, H*scale, W*scale, C), dtype=torch.float32)
        
        for i in tqdm(range(len(tile_coords)), desc="[FlashVSR] Processing tiles"):
            x1, y1, x2, y2 = tile_coords[i]
            input_tile = frames[:, y1:y2, x1:x2, :]
            
            LQ_tile, th, tw, F = prepare_input_tensor_for_tile(input_tile, device, scale=scale, dtype=dtype)
            LQ_tile = LQ_tile.to(device)
            
            output_tile_gpu = pipe(
                prompt="", negative_prompt="", cfg_scale=1.0, num_inference_steps=num_inference_steps_val, seed=0,
                tiled=tiled,
                tile_size=(tile_size_h, tile_size_w),
                tile_stride=(tile_stride_h, tile_stride_w),
                LQ_video=LQ_tile, num_frames=F, height=th, width=tw, is_full_block=False, if_buffer=True,
                topk_ratio=2.0*768*1280/(th*tw), 
                kv_ratio=3.0,
                local_range=11,
                color_fix = True,
            )
            
            # Get tensor output in [0, 1] range
            processed_tile_cpu_tensor = tensor2video(output_tile_gpu, return_tensor=True).cpu() # T H W C, [0, 1]
            
            mask = create_feather_mask((processed_tile_cpu_tensor.shape[1], processed_tile_cpu_tensor.shape[2]), dit_tile_overlap * scale).cpu().permute(0, 2, 3, 1) # 1 H W C
            # Expand mask to match number of frames
            mask_expanded = mask.repeat(processed_tile_cpu_tensor.shape[0], 1, 1, 1) # T H W C
            
            x1_s, y1_s = x1 * scale, y1 * scale
            x2_s, y2_s = x1_s + processed_tile_cpu_tensor.shape[2], y1_s + processed_tile_cpu_tensor.shape[1]
            
            final_output_canvas[:, y1_s:y2_s, x1_s:x2_s, :] += processed_tile_cpu_tensor * mask_expanded
            weight_sum_canvas[:, y1_s:y2_s, x1_s:x2_s, :] += mask_expanded
            del LQ_tile, output_tile_gpu, input_tile; clean_vram()
            
        weight_sum_canvas[weight_sum_canvas == 0] = 1.0
        video_output_tensor = final_output_canvas / weight_sum_canvas # T H W C, [0, 1]
        
        # Convert the final accumulated tensor to PIL Images
        video = (video_output_tensor * 255).clip(0, 255).numpy().astype(np.uint8)
        video = [Image.fromarray(frame) for frame in video]
        fps = original_fps
    else:
        # Non-tiled DiT logic
        LQ, th, tw, F, fps = prepare_input_tensor(video_path, scale=scale, dtype=torch.bfloat16, device=device)

        video = pipe(
            prompt="", negative_prompt="", cfg_scale=1.0, num_inference_steps=num_inference_steps_val, seed=0, 
            tiled=tiled,
            tile_size=(tile_size_h, tile_size_w),
            tile_stride=(tile_stride_h, tile_stride_w),
            LQ_video=LQ, num_frames=F, height=th, width=tw, is_full_block=False, if_buffer=True,
            topk_ratio=2.0*768*1280/(th*tw), 
            kv_ratio=3.0,
            local_range=11,
            color_fix = True,
        )
        video = tensor2video(video)

    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{os.path.basename(video_path)}_{scale}x.mp4")
    save_video(video, output_path, fps=fps, quality=6, audio_path=video_path)
    
    del pipe
    clean_vram()
    
    return output_path

with gr.Blocks() as demo:
    gr.Markdown("Note: If you are running into memory issues, try reducing the tile size and stride. You can also try setting the environment variable `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before running the script.")
    
    num_persistent_param_in_dit_slider = gr.Slider(minimum=0, maximum=10000000, step=100000, label="Persistent Parameters in DiT", value=0, interactive=True)
    
    with gr.Tabs():
        with gr.TabItem("Video"):
            with gr.Row():
                with gr.Column():
                    video_input = gr.Video(label="Input Video")
                    video_scale_slider = gr.Slider(minimum=1, maximum=4, step=1, label="Scale Factor", value=4)
                    video_num_inference_steps_slider = gr.Slider(minimum=1, maximum=100, step=1, label="Inference Steps", value=20)
                    video_tiled_checkbox = gr.Checkbox(label="Tiled VAE", value=True)
                    video_tiled_dit_checkbox = gr.Checkbox(label="Tiled DiT", value=False)
                    with gr.Row():
                        video_tile_size_h_slider = gr.Slider(minimum=32, maximum=256, step=16, label="VAE Tile Size Height", value=32)
                        video_tile_size_w_slider = gr.Slider(minimum=32, maximum=256, step=16, label="VAE Tile Size Width", value=64)
                    with gr.Row():
                        video_tile_stride_h_slider = gr.Slider(minimum=16, maximum=128, step=16, label="VAE Tile Stride Height", value=16)
                        video_tile_stride_w_slider = gr.Slider(minimum=16, maximum=128, step=16, label="VAE Tile Stride Width", value=32)
                    with gr.Row():
                        video_dit_tile_size_slider = gr.Slider(minimum=64, maximum=512, step=16, label="DiT Tile Size", value=256)
                        video_dit_tile_overlap_slider = gr.Slider(minimum=8, maximum=128, step=8, label="DiT Tile Overlap", value=24)
                    video_run_button = gr.Button("Run Video Inference")
                with gr.Column():
                    video_output = gr.Video(label="Output Video")

        with gr.TabItem("Image"):
            with gr.Row():
                with gr.Column():
                    image_input = gr.File(label="Input Image or Image Directory", file_count="multiple", file_types=["image", "directory"])
                    image_scale_slider = gr.Slider(minimum=1, maximum=4, step=1, label="Scale Factor", value=4)
                    image_num_inference_steps_slider = gr.Slider(minimum=1, maximum=100, step=1, label="Inference Steps", value=20)
                    image_tiled_vae_checkbox = gr.Checkbox(label="Tiled VAE (always recommended)", value=True, interactive=False) # Always true for image
                    with gr.Row():
                        image_tile_size_h_slider = gr.Slider(minimum=32, maximum=256, step=16, label="VAE Tile Size Height", value=32)
                        image_tile_size_w_slider = gr.Slider(minimum=32, maximum=256, step=16, label="VAE Tile Size Width", value=64)
                    with gr.Row():
                        image_tile_stride_h_slider = gr.Slider(minimum=16, maximum=128, step=16, label="VAE Tile Stride Height", value=16)
                        image_tile_stride_w_slider = gr.Slider(minimum=16, maximum=128, step=16, label="VAE Tile Stride Width", value=32)
                    with gr.Row():
                        image_dit_tile_size_slider = gr.Slider(minimum=64, maximum=512, step=16, label="DiT Tile Size", value=256)
                        image_dit_tile_overlap_slider = gr.Slider(minimum=8, maximum=128, step=8, label="DiT Tile Overlap", value=24)
                    image_run_inference_button = gr.Button("Upscale Image(s)")
                with gr.Column():
                    image_output = gr.Gallery(label="Output Image(s)")



    def process_image_input(files):
        if not files:
            return None
        # Gradio `gr.File` with file_count="multiple" returns a list of dictionaries
        # Each dict has 'name' (path), 'orig_name', 'size', 'mime', 'is_file', 'is_uploaded'
        # We need to determine if it's a single file or a directory containing multiple images.
        # If the user uploads multiple files, Gradio saves them to a temp directory.
        # If the user uploads a directory, Gradio gives the path to that directory.
        
        if len(files) == 1 and os.path.isdir(files[0]['name']):
            # User uploaded a directory
            return files[0]['name']
        elif all(file['mime'].startswith('image/') for file in files):
            # User uploaded one or more image files. Gradio puts them in a temp dir.
            # We need to get the parent directory of the first file if multiple,
            # or just the single file path if only one.
            if len(files) == 1:
                return files[0]['name']
            else:
                # If multiple files are uploaded, Gradio stores them in a temp directory.
                # A simple way is to take the directory of the first file.
                return os.path.dirname(files[0]['name'])
        else:
            raise gr.Error("Please upload image files or a single directory containing images.")

    video_run_button.click(
        fn=run_inference,
        inputs=[video_input, video_scale_slider, video_tiled_checkbox, video_tile_size_h_slider, video_tile_size_w_slider, video_tile_stride_h_slider, video_tile_stride_w_slider, num_persistent_param_in_dit_slider, video_tiled_dit_checkbox, video_dit_tile_size_slider, video_dit_tile_overlap_slider, video_num_inference_steps_slider],
        outputs=video_output,
    )
    
    image_run_inference_button.click(
        fn=lambda files, scale, tiled_vae, vae_tile_size_h, vae_tile_size_w, vae_tile_stride_h, vae_tile_stride_w, num_persistent, dit_tile_size, dit_tile_overlap, num_inference_steps_val:
           run_image_inference(
               process_image_input(files), 
               scale, 
               tiled_vae, 
               vae_tile_size_h, vae_tile_size_w, vae_tile_stride_h, vae_tile_stride_w, 
               num_persistent, 
               dit_tile_size, dit_tile_overlap,
               num_inference_steps_val
           ),
        inputs=[
            image_input, 
            image_scale_slider, 
            image_tiled_vae_checkbox, 
            image_tile_size_h_slider, 
            image_tile_size_w_slider, 
            image_tile_stride_h_slider, 
            image_tile_stride_w_slider, 
            num_persistent_param_in_dit_slider, 
            image_dit_tile_size_slider, 
            image_dit_tile_overlap_slider,
            image_num_inference_steps_slider
        ],
        outputs=image_output,
    )

demo.launch()