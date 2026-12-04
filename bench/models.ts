// The encoders the bench runs: ONNX files on Hugging Face, pinned to a revision and checked
// against their SHA-256. whisper-base/small are OpenAI's weights (converted by
// onnx-community); PhoWhisper-small is VinAI's Vietnamese fine-tune of whisper-small (BSD-3-Clause),
// converted by huuquyet. The same architecture runs equally fast whatever its weights.

export type Dtype = 'fp32' | 'fp16' | 'int8' | 'q4';

export interface EncoderFile {
  path: string;
  size: number;
  sha256: string;
}

export interface EncoderModel {
  repo: string;
  revision: string;
  mels: number;
  files: Partial<Record<Dtype, EncoderFile>>;
}

export const MODELS: Record<string, EncoderModel> = {
  'whisper-base': {
    repo: 'onnx-community/whisper-base',
    revision: '27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c',
    mels: 80,
    files: {
      fp32: { path: 'onnx/encoder_model.onnx', size: 82468078, sha256: 'a9f3b752833b49e880dec91ee5b6d936112be7c3ea07c221024ba493439f46fe' },
      fp16: { path: 'onnx/encoder_model_fp16.onnx', size: 41332612, sha256: 'ffba51b20185377c1b89362b1128148d0132de936a32b200af973da2a11a5369' },
      int8: { path: 'onnx/encoder_model_int8.onnx', size: 23201297, sha256: 'ca6177401f86a2c6b4dc5f7fc02fbca680678906bd0c22f6d89f0b80f124253f' },
      q4: { path: 'onnx/encoder_model_q4.onnx', size: 18772451, sha256: '9d4e9c31e8559e71de3e0e49d60b830951484699ef53747a4a06261bbbc8cb88' },
    },
  },
  'whisper-small': {
    repo: 'onnx-community/whisper-small',
    revision: '36050c46d777d46dc4b5f43f6d90574fc38f8732',
    mels: 80,
    files: {
      fp32: { path: 'onnx/encoder_model.onnx', size: 352825870, sha256: 'b37cd6625dc36f9178ec7539a1876b9680ea26a910097e092be39dc766320c7b' },
      fp16: { path: 'onnx/encoder_model_fp16.onnx', size: 176607756, sha256: '5549cd8666ff4b694ceb128bfa48b95bdcceec29075cf2c2212f90002cc058de' },
      int8: { path: 'onnx/encoder_model_int8.onnx', size: 92326127, sha256: '2601c9eb2d345c5916d4576d36f663a7c96589740fb2273828c48c3fc2c7db75' },
      q4: { path: 'onnx/encoder_model_q4.onnx', size: 66182104, sha256: '9f088ad0fe15ba2cf094c9fb22ac7fe1111fc9ef317c1e4d1f6a3bca38a931ba' },
    },
  },
  'phowhisper-small': {
    repo: 'huuquyet/PhoWhisper-small',
    revision: '515c6b55639f2944aa8b64f2b0268b41c944353c',
    mels: 80,
    files: {
      fp32: { path: 'onnx/encoder_model.onnx', size: 352812844, sha256: 'ab13fb271bacbf472aeba6f2114ad475da44c2d47ce76cf08b38ccfead7ccc2a' },
      int8: { path: 'onnx/encoder_model_quantized.onnx', size: 92289694, sha256: 'fd66a815bc5f0c452a8726b3ca48f4665d1d5352d00d7b9f4f4ef452c905de32' },
    },
  },
};

export const fileUrl = (m: EncoderModel, f: EncoderFile) => `https://huggingface.co/${m.repo}/resolve/${m.revision}/${f.path}`;
