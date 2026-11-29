// MeCab 0.996 in WebAssembly (web/wasm/mecab/, built by build_wasm.sh) for the jpn->qgb
// front end: tokenize.py's `import MeCab` is answered by web/py/runner.py, whose Tagger
// calls globasa_mecab_parse (set by src/pipeline.mjs) and so this module.
// One instance with the dictionary loaded serves every call. MeCab reads the dictionary
// into its own memory (no mmap in the build), so the files are removed from the module's
// file system afterwards and are held only once.
// Works in a browser worker and in Node (web/test/).

const DIC = "/mecab/ipadic-utf8";
export const DIC_FILES = ["char.bin", "dicrc", "matrix.bin", "sys.dic", "unk.dic"];

export class Mecab {
  // createMecab: the module factory (dist/wasm/mecab.mjs default export);
  // files: {name: Uint8Array} for DIC_FILES; wasm: Uint8Array of mecab.wasm (optional)
  static async create(createMecab, files, wasm = null) {
    const mod = await createMecab(wasm ? { wasmBinary: wasm } : {});
    const FS = mod.FS;
    FS.mkdirTree(DIC);
    for (const name of DIC_FILES) {
      if (!files[name]) throw new Error(`MeCab dictionary file missing: ${name}`);
      FS.writeFile(`${DIC}/${name}`, files[name]);
    }
    FS.writeFile("/mecab/mecabrc", `dicdir = ${DIC}\n`);
    const self = new Mecab(mod);
    self.taggers = new Map();
    self.tagger("");                                   // load the dictionary now
    for (const name of DIC_FILES) FS.unlink(`${DIC}/${name}`);
    return self;
  }

  constructor(mod) { this.mod = mod; }

  // args: extra MeCab arguments as JPN_MECAB_ARGS gives them (a -d there is ignored:
  // the browser has one dictionary)
  tagger(args) {
    const key = args.replace(/(^|\s)-d\s*\S+/g, " ").trim();
    let t = this.taggers.get(key);
    if (t === undefined) {
      const arg = `mecab -r /mecab/mecabrc -d ${DIC} ${key}`.trim();
      t = this.withString(arg, (p) => this.mod._glue_new(p));
      if (!t) throw new Error(`MeCab: ${this.mod.UTF8ToString(this.mod._glue_error(0))}`);
      this.taggers.set(key, t);
    }
    return t;
  }

  parse(text, args = "") {
    const t = this.tagger(args);
    return this.withString(text, (p) => this.mod.UTF8ToString(this.mod._glue_parse(t, p)));
  }

  charset(args = "") { return this.mod.UTF8ToString(this.mod._glue_charset(this.tagger(args))); }

  // a NUL-terminated UTF-8 copy of s on the module's heap for fn (not on its small stack)
  withString(s, fn) {
    const bytes = new TextEncoder().encode(s);
    const p = this.mod._malloc(bytes.length + 1);
    this.mod.HEAPU8.set(bytes, p);
    this.mod.HEAPU8[p + bytes.length] = 0;
    try { return fn(p); } finally { this.mod._free(p); }
  }
}
