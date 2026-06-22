// 流程：解码 JPEG → 双线性缩放到 224×224 → ImageNet 归一化 → tract 推理
//       → 动作反归一化 → 按 (left_vel - right_vel) 的符号判定左/右转。
// 引擎为 Rust 的 tract，JPEG 解码为 Rust 的 jpeg-decoder；
// 交叉编译成 riscv64-musl 完全静态二进制。

use std::path::Path;
use tract_onnx::prelude::*;

// ---- 固定的模型 / 数据集参数（来自 act_params.json）------------------------

const IMAGE_W: usize = 224;
const IMAGE_H: usize = 224;
const IMAGE_C: usize = 3;

const STATE_DIM: usize = 2;
const ACTION_CHUNK: usize = 8;
const ACTION_DIM: usize = 3;

const IMAGE_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGE_STD: [f32; 3] = [0.229, 0.224, 0.225];

const STATE_Q01: [f32; STATE_DIM] = [-0.079_000_004, 0.0];
const STATE_Q99: [f32; STATE_DIM] = [0.200_000_003, 0.200_000_003];

const ACTION_Q01: [f32; ACTION_DIM] = [-0.100_000_001, 0.0, 0.0];
const ACTION_Q99: [f32; ACTION_DIM] = [0.200_000_003, 0.200_000_003, 0.0];


// 部署模型：直接从原始 PyTorch checkpoint 导出的 fp32 ONNX
//（infer_cvae=True，确定性），输入 image[1,1,3,224,224] + state[1,2]，
// 输出 action[1,8,3]，CVAE latent 已作为常量烘焙进图。
// tract 运行该 fp32 图数值稳定、与原模型对齐。详见 model/README.md。
const DEFAULT_MODEL: &str = "/root/OScompetition/act-rust/model/act_clean_fp16w.onnx";
const DEFAULT_IMAGE: &str =
    "/root/OScompetition/repos/act-starryos-deploy/qemu_act_experiment/data/frame_000227.jpg";

// ---- 预处理 ----------------------------------------------------------------

struct Rgb {
    w: usize,
    h: usize,
    pixels: Vec<u8>, // 交错存储的 RGB，按行优先
}

fn decode_jpeg(path: &str) -> TractResult<Rgb> {
    let file = std::fs::File::open(path)
        .map_err(|e| TractError::msg(format!("failed to open image {path}: {e}")))?;
    let mut decoder = jpeg_decoder::Decoder::new(std::io::BufReader::new(file));
    let pixels = decoder
        .decode()
        .map_err(|e| TractError::msg(format!("failed to decode jpeg {path}: {e}")))?;
    let info = decoder
        .info()
        .ok_or_else(|| TractError::msg(format!("missing jpeg info for {path}")))?;

    let (w, h) = (info.width as usize, info.height as usize);
    // 不论源像素格式如何，统一规整为交错 RGB。
    let rgb = match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => pixels,
        jpeg_decoder::PixelFormat::L8 => {
            let mut out = Vec::with_capacity(w * h * 3);
            for g in pixels {
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        other => return Err(TractError::msg(format!("unsupported jpeg pixel format: {other:?}"))),
    };
    Ok(Rgb { w, h, pixels: rgb })
}

/// 双线性缩放到 224×224 + ImageNet 归一化，输出 NCHW 布局。
/// 像素中心映射 `src = (dst + 0.5) * scale - 0.5`，与参考 C++ 的
/// `LoadAndPreprocessImage` 完全一致。
fn preprocess_image(img: &Rgb) -> Vec<f32> {
    let mut nchw = vec![0.0f32; IMAGE_C * IMAGE_H * IMAGE_W];
    let scale_x = img.w as f32 / IMAGE_W as f32;
    let scale_y = img.h as f32 / IMAGE_H as f32;

    for y in 0..IMAGE_H {
        let src_y = (y as f32 + 0.5) * scale_y - 0.5;
        let y0 = (src_y.floor() as isize).clamp(0, img.h as isize - 1) as usize;
        let y1 = (y0 + 1).min(img.h - 1);
        let wy = src_y - y0 as f32;
        for x in 0..IMAGE_W {
            let src_x = (x as f32 + 0.5) * scale_x - 0.5;
            let x0 = (src_x.floor() as isize).clamp(0, img.w as isize - 1) as usize;
            let x1 = (x0 + 1).min(img.w - 1);
            let wx = src_x - x0 as f32;

            let p00 = (y0 * img.w + x0) * 3;
            let p01 = (y0 * img.w + x1) * 3;
            let p10 = (y1 * img.w + x0) * 3;
            let p11 = (y1 * img.w + x1) * 3;

            for c in 0..3 {
                let top = img.pixels[p00 + c] as f32 * (1.0 - wx)
                    + img.pixels[p01 + c] as f32 * wx;
                let bot = img.pixels[p10 + c] as f32 * (1.0 - wx)
                    + img.pixels[p11 + c] as f32 * wx;
                let pixel = (top * (1.0 - wy) + bot * wy) / 255.0;
                nchw[c * IMAGE_H * IMAGE_W + y * IMAGE_W + x] =
                    (pixel - IMAGE_MEAN[c]) / IMAGE_STD[c];
            }
        }
    }
    nchw
}

fn normalize_state(state: [f32; STATE_DIM]) -> [f32; STATE_DIM] {
    let mut out = [0.0f32; STATE_DIM];
    for i in 0..STATE_DIM {
        let mut denom = STATE_Q99[i] - STATE_Q01[i];
        if denom == 0.0 {
            denom = 1e-8;
        }
        out[i] = 2.0 * (state[i] - STATE_Q01[i]) / denom - 1.0;
    }
    out
}

fn denormalize_action(action_norm: &[f32]) -> Vec<f32> {
    action_norm
        .iter()
        .enumerate()
        .map(|(i, &a)| {
            let d = i % ACTION_DIM;
            let mut denom = ACTION_Q99[d] - ACTION_Q01[d];
            if denom == 0.0 {
                denom = 1e-8;
            }
            (a + 1.0) * 0.5 * denom + ACTION_Q01[d]
        })
        .collect()
}

// 判向依据左右轮速差 (left_vel - right_vel) 的符号。竞赛只考察左/右转
//（"直行不做考察"），所以 deadband 默认 0——只要差值非零即视为转向。
// deadband 设大了会把（往往很小的）转向信号压没，错判成 "straight"。
fn turn_decision(left: f32, right: f32, deadband: f32) -> &'static str {
    let diff = left - right;
    if diff.abs() <= deadband {
        "straight"
    } else if diff > 0.0 {
        "right"
    } else {
        "left"
    }
}

// ---- 主程序 ----------------------------------------------------------------

struct Args {
    model: String,
    image: String,
    state: [f32; STATE_DIM],
    deadband: f32,
    print_chunk: bool,
}

fn parse_args() -> Args {
    let mut a = Args {
        model: DEFAULT_MODEL.to_string(),
        image: DEFAULT_IMAGE.to_string(),
        state: [0.0, 0.0],
        deadband: 0.0,
        print_chunk: false,
    };
    let argv: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < argv.len() {
        match argv[i].as_str() {
            "--model" => { i += 1; a.model = argv[i].clone(); }
            "--image" => { i += 1; a.image = argv[i].clone(); }
            "--state" => {
                a.state[0] = argv[i + 1].parse().unwrap_or(0.0);
                a.state[1] = argv[i + 2].parse().unwrap_or(0.0);
                i += 2;
            }
            "--deadband" => { i += 1; a.deadband = argv[i].parse().unwrap_or(0.01); }
            "--print-chunk" => a.print_chunk = true,
            other => eprintln!("warning: ignoring unknown argument {other}"),
        }
        i += 1;
    }
    a
}

fn main() -> TractResult<()> {
    let args = parse_args();

    if !Path::new(&args.model).exists() {
        return Err(TractError::msg(format!("model not found: {}", args.model)));
    }

    eprintln!("loading model: {}", args.model);
    let typed = tract_onnx::onnx()
        .model_for_path(&args.model)?
        .into_typed()?;
    let model = if std::env::var("ACT_NO_OPT").is_ok() {
        eprintln!("running UNOPTIMIZED graph (ACT_NO_OPT set)");
        typed.into_runnable()?
    } else {
        typed.into_optimized()?.into_runnable()?
    };
    eprintln!("model loaded OK");

    // 1. 图像——也可直接加载原始 NCHW f32 张量（用于引擎间交叉校验）
    let image = if let Ok(raw) = std::env::var("ACT_RAW_IMAGE") {
        eprintln!("image: raw f32 tensor {raw}");
        let bytes = std::fs::read(&raw)
            .map_err(|e| TractError::msg(format!("read {raw}: {e}")))?;
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect::<Vec<f32>>()
    } else {
        let rgb = decode_jpeg(&args.image)?;
        eprintln!("image: {} ({}x{})", args.image, rgb.w, rgb.h);
        preprocess_image(&rgb)
    };

    // 2. 状态归一化
    let state_norm = normalize_state(args.state);

    // 3. 构造张量——输入为 (image, state)。图像多一个相机/时间轴
    //    [1, 1, 3, 224, 224]；CVAE latent 已烘焙进模型。
    let image_t = Tensor::from_shape(&[1, 1, IMAGE_C, IMAGE_H, IMAGE_W], &image)?;
    let state_t = Tensor::from_shape(&[1, STATE_DIM], &state_norm)?;

    let outputs = model.run(tvec!(image_t.into(), state_t.into()))?;
    let out = outputs[0].to_array_view::<f32>()?;
    let out_shape = out.shape().to_vec();
    let action_norm: Vec<f32> = out.iter().copied().collect();

    // 4. 反归一化
    let action = denormalize_action(&action_norm);

    // 5. 判向（取动作链的第一步）
    let left = action[0];
    let right = action[1];
    let gripper = if action.len() > 2 { action[2] } else { 0.0 };
    let diff = left - right;
    let decision = turn_decision(left, right, args.deadband);

    println!("model: {}", args.model);
    println!("image: {}", args.image);
    println!("state_raw: [{}, {}]", args.state[0], args.state[1]);
    println!("state_norm: [{}, {}]", state_norm[0], state_norm[1]);
    println!("output_shape: {out_shape:?}");
    println!(
        "first_step: left_vel={left:.6} right_vel={right:.6} gripper_target={gripper:.6e} \
         diff={diff:.6} decision={decision}"
    );

    if args.print_chunk {
        let steps = action.len() / ACTION_DIM;
        for t in 0..steps.min(ACTION_CHUNK) {
            let b = t * ACTION_DIM;
            println!(
                "step[{t}]: {:.6} {:.6} {:.6}",
                action[b],
                action[b + 1],
                action[b + 2]
            );
        }
    }

    Ok(())
}
