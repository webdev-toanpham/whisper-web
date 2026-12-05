// The models the benches run: ONNX files on Hugging Face, pinned to a revision and checked
// (SHA-256 for LFS files, the git blob hash for the others).
//
// whisper-base/small are OpenAI's weights, converted by onnx-community. PhoWhisper-base and
// -small are VinAI's Vietnamese fine-tunes of whisper-base and -small (BSD-3-Clause), converted
// by huuquyet (fp32 and int8 only). The same architecture runs equally fast whatever its weights. The three share
// one tokenizer (the same vocab.json and added_tokens.json).

export type Dtype = 'fp32' | 'fp16' | 'int8' | 'q4';

export interface HubFile {
  path: string;
  size: number;
  /** LFS files. */
  sha256?: string;
  /** Other files: git's blob hash (SHA-1 of "blob <size>\0" + the bytes). */
  gitSha1?: string;
}

export interface WhisperModel {
  repo: string;
  revision: string;
  mels: number;
  /** The decoder's layers, attention heads and head size. */
  layers: number;
  heads: number;
  headDim: number;
  encoder: Partial<Record<Dtype, HubFile>>;
  decoder: Partial<Record<Dtype, HubFile>>;
  generationConfig: HubFile;
}

const VOCAB: HubFile = { path: 'vocab.json', size: 1036584, gitSha1: '90e797dd4fd05d9dea443d702ca06be2463c5f2f' };
const ADDED: HubFile = { path: 'added_tokens.json', size: 34604, gitSha1: 'e3d256c988462aa153dcabe2aa38b8e9b436c06f' };
/** The tokenizer's files, in any of the repos. */
export const TOKENIZER = { vocab: VOCAB, added: ADDED };

export const MODELS: Record<string, WhisperModel> = {
  'whisper-base': {
    repo: 'onnx-community/whisper-base',
    revision: '27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c',
    mels: 80,
    layers: 6,
    heads: 8,
    headDim: 64,
    encoder: {
      fp32: { path: 'onnx/encoder_model.onnx', size: 82468078, sha256: 'a9f3b752833b49e880dec91ee5b6d936112be7c3ea07c221024ba493439f46fe' },
      fp16: { path: 'onnx/encoder_model_fp16.onnx', size: 41332612, sha256: 'ffba51b20185377c1b89362b1128148d0132de936a32b200af973da2a11a5369' },
      int8: { path: 'onnx/encoder_model_int8.onnx', size: 23201297, sha256: 'ca6177401f86a2c6b4dc5f7fc02fbca680678906bd0c22f6d89f0b80f124253f' },
      q4: { path: 'onnx/encoder_model_q4.onnx', size: 18772451, sha256: '9d4e9c31e8559e71de3e0e49d60b830951484699ef53747a4a06261bbbc8cb88' },
    },
    decoder: {
      fp32: { path: 'onnx/decoder_model_merged.onnx', size: 208521528, sha256: '514903744bb1b45803ec571af99b31110491c6f77b0a154825866995fb124b73' },
      fp16: { path: 'onnx/decoder_model_merged_fp16.onnx', size: 104727818, sha256: '2078fb08b753e3a74120e6a52446eef1b98f6152d1da43658731367a93fd71a4' },
      int8: { path: 'onnx/decoder_model_merged_int8.onnx', size: 53693315, sha256: 'fa3ef9902734ce5ae6f9ef2bdb2ba9a6c4b5785b09f4f420ce036573dc9d090b' },
      q4: { path: 'onnx/decoder_model_merged_q4.onnx', size: 123602419, sha256: '09f83b71ceedc97dab1d90b914715dc532a646a147abda11d83c64867b7c319c' },
    },
    generationConfig: { path: 'generation_config.json', size: 3832, gitSha1: 'a57cdbf036979f80bb7ff092a0fee6256a81d329' },
  },
  'whisper-small': {
    repo: 'onnx-community/whisper-small',
    revision: '36050c46d777d46dc4b5f43f6d90574fc38f8732',
    mels: 80,
    layers: 12,
    heads: 12,
    headDim: 64,
    encoder: {
      fp32: { path: 'onnx/encoder_model.onnx', size: 352825870, sha256: 'b37cd6625dc36f9178ec7539a1876b9680ea26a910097e092be39dc766320c7b' },
      fp16: { path: 'onnx/encoder_model_fp16.onnx', size: 176607756, sha256: '5549cd8666ff4b694ceb128bfa48b95bdcceec29075cf2c2212f90002cc058de' },
      int8: { path: 'onnx/encoder_model_int8.onnx', size: 92326127, sha256: '2601c9eb2d345c5916d4576d36f663a7c96589740fb2273828c48c3fc2c7db75' },
      q4: { path: 'onnx/encoder_model_q4.onnx', size: 66182104, sha256: '9f088ad0fe15ba2cf094c9fb22ac7fe1111fc9ef317c1e4d1f6a3bca38a931ba' },
    },
    decoder: {
      fp32: { path: 'onnx/decoder_model_merged.onnx', size: 615324301, sha256: '6ed5e35feaba79ad2e89b368ddc7b4ddaa3c00b4c37a664375d3428a76fecc6a' },
      fp16: { path: 'onnx/decoder_model_merged_fp16.onnx', size: 308583076, sha256: '22aba6c7f5193701cbe1519051b6ef097eb530ad6887b7093065ec59b830f61d' },
      int8: { path: 'onnx/decoder_model_merged_int8.onnx', size: 156750845, sha256: 'ec07c3cbb64172c39791e26ee870a65ac22b458c36722bfe2776b3dbf741e0c9' },
      q4: { path: 'onnx/decoder_model_merged_q4.onnx', size: 233149327, sha256: '795c61b344576719c2b249cc9911c78b4cc552c8c6a5407be21a3380a0791b13' },
    },
    generationConfig: { path: 'generation_config.json', size: 3893, gitSha1: '703dc78ee83e87fca3ace72170253cdfe4cd2d13' },
  },
  'phowhisper-base': {
    repo: 'huuquyet/PhoWhisper-base',
    revision: '7623a803636be73f54c30dfa4ce1c42cdc9bbbcf',
    mels: 80,
    layers: 6,
    heads: 8,
    headDim: 64,
    encoder: {
      fp32: { path: 'onnx/encoder_model.onnx', size: 82461622, sha256: '42a2fb35d4d31cf0f1040df4c04415a297de1718931f8f40804eb3b1de83e8a5' },
      int8: { path: 'onnx/encoder_model_quantized.onnx', size: 23183302, sha256: 'c6679e3deb48907533a51da9a9c58ae0feab36c074fe826a45ab4ecaff755c44' },
    },
    decoder: {
      fp32: { path: 'onnx/decoder_model_merged.onnx', size: 208491287, sha256: '96ecf3b6999f507430becfb964d7cdc9f60a116d3fccc2a990585ffb9b735ae0' },
      int8: { path: 'onnx/decoder_model_merged_quantized.onnx', size: 53617059, sha256: '7aab16e3dce2b8a64a9f2f551766146c0ac8183d5218e4738d92b4aca5f5345a' },
    },
    generationConfig: { path: 'generation_config.json', size: 3832, gitSha1: '6237d7497bf0f1126f69db4d24ed5c406a78fcaf' },
  },
  'phowhisper-small': {
    repo: 'huuquyet/PhoWhisper-small',
    revision: '515c6b55639f2944aa8b64f2b0268b41c944353c',
    mels: 80,
    layers: 12,
    heads: 12,
    headDim: 64,
    encoder: {
      fp32: { path: 'onnx/encoder_model.onnx', size: 352812844, sha256: 'ab13fb271bacbf472aeba6f2114ad475da44c2d47ce76cf08b38ccfead7ccc2a' },
      int8: { path: 'onnx/encoder_model_quantized.onnx', size: 92289694, sha256: 'fd66a815bc5f0c452a8726b3ca48f4665d1d5352d00d7b9f4f4ef452c905de32' },
    },
    decoder: {
      fp32: { path: 'onnx/decoder_model_merged.onnx', size: 615265438, sha256: '24e79d0773eea1a54f0f491d531be8e75b1e14c794bc4c70bdace6a1393ff95e' },
      int8: { path: 'onnx/decoder_model_merged_quantized.onnx', size: 156599474, sha256: '218ccd2063c1b1601d6d5ebae9d84a9d1059223bcd110acf284fb0b38b3fa533' },
    },
    generationConfig: { path: 'generation_config.json', size: 3893, gitSha1: 'f22b3492dd2fc82d796bb2053cbc2ab4b1b32c29' },
  },
};

export const fileUrl = (m: { repo: string; revision: string }, f: HubFile) => `https://huggingface.co/${m.repo}/resolve/${m.revision}/${f.path}`;
