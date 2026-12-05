// The models whisper-web runs: VinAI's PhoWhisper (Whisper fine-tuned on 844 hours of
// Vietnamese, BSD-3-Clause), as int8 ONNX files on Hugging Face (huuquyet's conversions),
// pinned. Only the int8 encoder and decoder are downloaded, and the tokenizer.

import type { HubFile, HubRepo } from './files';

export interface ModelFiles extends HubRepo {
  encoder: HubFile;
  decoder: HubFile;
  vocab: HubFile;
  addedTokens: HubFile;
  generationConfig: HubFile;
}

const VOCAB: HubFile = { path: 'vocab.json', size: 1036584, gitSha1: '90e797dd4fd05d9dea443d702ca06be2463c5f2f' };
const ADDED: HubFile = { path: 'added_tokens.json', size: 34604, gitSha1: 'e3d256c988462aa153dcabe2aa38b8e9b436c06f' };

export const MODELS = {
  /** 77 MB to download, about 160 MB of memory: phones. Word error rate on FLEURS (vi): ~14%. */
  'phowhisper-base': {
    repo: 'huuquyet/PhoWhisper-base',
    revision: '7623a803636be73f54c30dfa4ce1c42cdc9bbbcf',
    encoder: { path: 'onnx/encoder_model_quantized.onnx', size: 23183302, sha256: 'c6679e3deb48907533a51da9a9c58ae0feab36c074fe826a45ab4ecaff755c44' },
    decoder: { path: 'onnx/decoder_model_merged_quantized.onnx', size: 53617059, sha256: '7aab16e3dce2b8a64a9f2f551766146c0ac8183d5218e4738d92b4aca5f5345a' },
    vocab: VOCAB,
    addedTokens: ADDED,
    generationConfig: { path: 'generation_config.json', size: 3832, gitSha1: '6237d7497bf0f1126f69db4d24ed5c406a78fcaf' },
  },
  /** 250 MB to download, about 450 MB of memory: computers. Word error rate on FLEURS (vi): ~8%. */
  'phowhisper-small': {
    repo: 'huuquyet/PhoWhisper-small',
    revision: '515c6b55639f2944aa8b64f2b0268b41c944353c',
    encoder: { path: 'onnx/encoder_model_quantized.onnx', size: 92289694, sha256: 'fd66a815bc5f0c452a8726b3ca48f4665d1d5352d00d7b9f4f4ef452c905de32' },
    decoder: { path: 'onnx/decoder_model_merged_quantized.onnx', size: 156599474, sha256: '218ccd2063c1b1601d6d5ebae9d84a9d1059223bcd110acf284fb0b38b3fa533' },
    vocab: VOCAB,
    addedTokens: ADDED,
    generationConfig: { path: 'generation_config.json', size: 3893, gitSha1: 'f22b3492dd2fc82d796bb2053cbc2ab4b1b32c29' },
  },
} satisfies Record<string, ModelFiles>;

export type ModelName = keyof typeof MODELS;
