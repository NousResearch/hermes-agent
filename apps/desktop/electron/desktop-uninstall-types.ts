export type NativeRemoval =
  | { kind: 'nix' | 'external' | 'windows' | 'macDefault' | 'linuxDefault' }
  | { kind: 'mac'; bundle: string; folder: string }
  | { kind: 'appImage' | 'directory'; path: string }
