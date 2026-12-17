/*
 * structure-kernel.js
 *
 * Browser-side structure parsing and HS-AFM height simulation for the
 * Structure lab page. The tip-dilation / log-sum-exp height kernel is a
 * JavaScript adaptation of synth-afm by George Elkins (elkins-lab/synth-afm,
 * MIT):
 *
 *   synth_afm.io.load_coords_and_radii
 *   synth_afm.kernels.tip_sample_height_map
 *   synth_afm.constants.VDW_RADII
 *
 * The original implementation is Python + JAX + biotite. This module is a
 * dependency-free browser port for exploratory, local-only use; it is not the
 * JAX package and it does not include differentiable fitting, dynamics,
 * scanning-lag movies, substrate tilt or force maps.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.StructureAFM = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const VDW_RADII = Object.freeze({
    H: 1.20,
    C: 1.70,
    N: 1.55,
    O: 1.52,
    P: 1.80,
    S: 1.80,
    CA: 1.70, // synth-afm defines CA as an alpha-carbon radius; used as the fallback for element CA
  });
  const DEFAULT_ATOM_RADIUS = 1.70;
  const WATER_RESIDUES = new Set(["HOH", "WAT", "H2O", "DOD", "TIP3", "TIP3P", "SOL"]);
  const TWO_LETTER_ELEMENTS = new Set([
    "AG", "AL", "AS", "AU", "BA", "BR", "CA", "CD", "CL", "CO", "CR", "CS", "CU",
    "FE", "GA", "GE", "HE", "HG", "IN", "IR", "KR", "LI", "LU", "MG", "MN", "MO",
    "NA", "NB", "NE", "NI", "OS", "PB", "PD", "PT", "RB", "RE", "RU", "SB", "SE",
    "SI", "SN", "SR", "TE", "TI", "XE", "ZN", "ZR",
  ]);

  const MAX_ATOMS_DEFAULT = 50000;
  const MAX_GRID_DEFAULT = 256;
  const SMOOTHNESS = 0.5;

  function finiteNumber(value) {
    const number = Number(value);
    return Number.isFinite(number) ? number : null;
  }

  function round(value, places) {
    const factor = Math.pow(10, places);
    return Math.round(value * factor) / factor;
  }

  function radiusForElement(element) {
    const key = String(element || "").trim().toUpperCase();
    return VDW_RADII[key] !== undefined ? VDW_RADII[key] : DEFAULT_ATOM_RADIUS;
  }

  function inferElementFromName(atomName, record) {
    const cleaned = String(atomName || "").trim().toUpperCase().replace(/\d+/g, "");
    if (!cleaned) return "";
    if (record === "HETATM" && cleaned === "CA") return "CA";
    if (TWO_LETTER_ELEMENTS.has(cleaned.slice(0, 2)) && cleaned.length <= 2) return cleaned.slice(0, 2);
    if (cleaned === "CL" || cleaned === "BR" || cleaned === "FE" || cleaned === "ZN" || cleaned === "MG" || cleaned === "NA") {
      return cleaned;
    }
    return cleaned.charAt(0);
  }

  function makeAtom(record, atomName, resName, chain, resSeq, altLoc, x, y, z, element, radius) {
    return {
      record: record,
      atomName: atomName,
      resName: resName,
      chain: chain,
      resSeq: resSeq,
      altLoc: altLoc,
      x: x,
      y: y,
      z: z,
      element: element,
      r: radius,
    };
  }

  function keepResidue(resName, options) {
    if (options.excludeWater && WATER_RESIDUES.has(String(resName || "").toUpperCase())) return false;
    return true;
  }

  function parsePDB(text, options) {
    const opts = Object.assign({ includeHetatm: true, excludeWater: true, maxAtoms: MAX_ATOMS_DEFAULT }, options || {});
    const atoms = [];
    const lines = String(text || "").split(/\r?\n/);
    let firstModel = null;
    let hasModels = false;

    for (let index = 0; index < lines.length; index++) {
      const raw = lines[index];
      const record = raw.slice(0, 6).trim();

      if (record === "MODEL") {
        const modelText = raw.slice(10).trim();
        const model = modelText ? parseInt(modelText, 10) : firstModel + 1;
        if (!hasModels) {
          hasModels = true;
          firstModel = Number.isFinite(model) ? model : 1;
        } else if (Number.isFinite(model) && model !== firstModel) {
          break;
        }
        continue;
      }
      if (record === "ENDMDL" && hasModels) break;
      if (record !== "ATOM" && record !== "HETATM") continue;
      if (record === "HETATM" && !opts.includeHetatm) continue;

      const line = raw.padEnd(80, " ");
      const atomName = line.slice(12, 16).trim();
      const altLoc = line[16] || " ";
      const resName = line.slice(17, 20).trim();
      const chain = line.slice(21, 22).trim();
      const resSeq = line.slice(22, 26).trim();
      const x = finiteNumber(line.slice(30, 38));
      const y = finiteNumber(line.slice(38, 46));
      const z = finiteNumber(line.slice(46, 54));
      if (x === null || y === null || z === null) continue;
      if (!keepResidue(resName, opts)) continue;

      let element = line.slice(76, 78).trim().toUpperCase();
      if (!element) element = inferElementFromName(atomName, record);
      atoms.push(makeAtom(record, atomName, resName, chain, resSeq, altLoc, x, y, z, element, radiusForElement(element)));
      if (atoms.length > opts.maxAtoms) {
        throw new Error(`Structure contains more than ${opts.maxAtoms.toLocaleString()} atoms. Increase the pixel size or use a smaller structure.`);
      }
    }

    if (!atoms.length) throw new Error("No atom records were found in this PDB file.");
    return { format: "pdb", atoms: atoms, warnings: [] };
  }

  function tokenizeCIFLine(line) {
    const tokens = [];
    let i = 0;
    const n = line.length;
    while (i < n) {
      while (i < n && /\s/.test(line[i])) i++;
      if (i >= n) break;
      if (line[i] === "#") break;
      if (line[i] === "'" || line[i] === '"') {
        const quote = line[i++];
        const start = i;
        while (i < n && line[i] !== quote) i++;
        tokens.push(line.slice(start, i));
        if (i < n) i++;
      } else {
        const start = i;
        while (i < n && !/\s/.test(line[i])) i++;
        tokens.push(line.slice(start, i));
      }
    }
    return tokens;
  }

  function findAtomSiteLoop(lines) {
    let inTextBlock = false;
    for (let i = 0; i < lines.length; i++) {
      const raw = lines[i];
      const line = raw.trim();

      if (inTextBlock) {
        if (raw.startsWith(";")) inTextBlock = false;
        continue;
      }
      if (raw.startsWith(";")) {
        inTextBlock = true;
        continue;
      }
      if (line.toLowerCase() !== "loop_") continue;

      let j = i + 1;
      const tags = [];
      while (j < lines.length) {
        const tag = lines[j].trim();
        if (tag.startsWith("_")) {
          tags.push(tag);
          j++;
        } else {
          break;
        }
      }
      if (tags.some((tag) => tag.toLowerCase().startsWith("_atom_site."))) {
        return { tags: tags, dataStart: j };
      }
      i = Math.max(i, j - 1);
    }
    return null;
  }

  function parseMMCIF(text, options) {
    const opts = Object.assign({ includeHetatm: true, excludeWater: true, maxAtoms: MAX_ATOMS_DEFAULT }, options || {});
    const lines = String(text || "").split(/\r?\n/);
    const found = findAtomSiteLoop(lines);
    if (!found) throw new Error("No _atom_site loop was found in this mmCIF file.");

    const fields = found.tags.map((tag) => tag.slice("_atom_site.".length).toLowerCase());
    const column = (name) => fields.indexOf(name);
    const required = ["cartn_x", "cartn_y", "cartn_z"];
    for (const name of required) {
      if (column(name) < 0) throw new Error(`mmCIF _atom_site loop is missing the required ${name} field.`);
    }

    const idx = {
      group: column("group_pdb"),
      type: column("type_symbol"),
      atom: column("label_atom_id") >= 0 ? column("label_atom_id") : column("auth_atom_id"),
      comp: column("label_comp_id") >= 0 ? column("label_comp_id") : column("auth_comp_id"),
      chain: column("auth_asym_id") >= 0 ? column("auth_asym_id") : column("label_asym_id"),
      alt: column("label_alt_id"),
      model: column("pdbx_pdb_model_num"),
      x: column("cartn_x"),
      y: column("cartn_y"),
      z: column("cartn_z"),
    };

    const atoms = [];
    let tokenBuffer = [];
    let firstModel = null;

    for (let lineIndex = found.dataStart; lineIndex < lines.length; lineIndex++) {
      const raw = lines[lineIndex];
      const line = raw.trim();
      if (!line) continue;
      if (line.startsWith("#") || line.startsWith("_") || line.toLowerCase() === "loop_" || /^data_/i.test(line) || /^save_/i.test(line)) {
        break;
      }
      if (raw.startsWith(";")) break;

      tokenBuffer = tokenBuffer.concat(tokenizeCIFLine(line));
      while (tokenBuffer.length >= fields.length) {
        const row = tokenBuffer.slice(0, fields.length);
        tokenBuffer = tokenBuffer.slice(fields.length);

        if (idx.model >= 0) {
          const modelValue = row[idx.model];
          if (modelValue && modelValue !== "." && modelValue !== "?") {
            if (firstModel === null) firstModel = modelValue;
            if (modelValue !== firstModel) continue;
          }
        }

        const record = idx.group >= 0 ? String(row[idx.group]).toUpperCase() : "ATOM";
        if (record !== "ATOM" && record !== "HETATM") continue;
        if (record === "HETATM" && !opts.includeHetatm) continue;

        const resName = idx.comp >= 0 ? row[idx.comp] : "";
        if (!keepResidue(resName, opts)) continue;

        const x = finiteNumber(row[idx.x]);
        const y = finiteNumber(row[idx.y]);
        const z = finiteNumber(row[idx.z]);
        if (x === null || y === null || z === null) continue;

        let element = idx.type >= 0 ? String(row[idx.type] || "").trim().toUpperCase() : "";
        if (element === "." || element === "?") element = "";
        const atomName = idx.atom >= 0 ? String(row[idx.atom] || "").trim() : "";
        if (!element) element = inferElementFromName(atomName, record);

        atoms.push(makeAtom(
          record,
          atomName,
          String(resName || "").trim(),
          idx.chain >= 0 ? String(row[idx.chain] || "").trim() : "",
          "",
          idx.alt >= 0 ? String(row[idx.alt] || " ").trim() : " ",
          x, y, z, element, radiusForElement(element)
        ));
        if (atoms.length > opts.maxAtoms) {
          throw new Error(`Structure contains more than ${opts.maxAtoms.toLocaleString()} atoms. Increase the pixel size or use a smaller structure.`);
        }
      }
    }

    if (!atoms.length) throw new Error("No usable atom records were found in the mmCIF _atom_site loop.");
    return { format: "mmcif", atoms: atoms, warnings: [] };
  }

  function parseStructure(text, fileName, options) {
    const name = String(fileName || "").toLowerCase();
    const looksLikeCif = name.endsWith(".cif") || name.endsWith(".mmcif") || /(^|\n)\s*data_/i.test(text) || text.includes("_atom_site.");
    if (looksLikeCif && text.includes("_atom_site.")) return parseMMCIF(text, options);
    return parsePDB(text, options);
  }

  /* ------------------------------------------------------------------------
     Orientation and coordinate transforms
     ------------------------------------------------------------------------ */

  function jacobiEigen3(cov) {
    const a = [
      [cov[0][0], cov[0][1], cov[0][2]],
      [cov[1][0], cov[1][1], cov[1][2]],
      [cov[2][0], cov[2][1], cov[2][2]],
    ];
    const v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

    for (let sweep = 0; sweep < 50; sweep++) {
      let p = 0;
      let q = 1;
      let max = Math.abs(a[0][1]);
      if (Math.abs(a[0][2]) > max) {
        p = 0;
        q = 2;
        max = Math.abs(a[0][2]);
      }
      if (Math.abs(a[1][2]) > max) {
        p = 1;
        q = 2;
        max = Math.abs(a[1][2]);
      }
      if (max < 1e-13) break;

      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1);
      const s = t * c;
      const app = a[p][p];
      const aqq = a[q][q];
      const apq = a[p][q];

      a[p][p] = app - t * apq;
      a[q][q] = aqq + t * apq;
      a[p][q] = 0;
      a[q][p] = 0;

      for (let r = 0; r < 3; r++) {
        if (r === p || r === q) continue;
        const arp = a[r][p];
        const arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
      }

      for (let r = 0; r < 3; r++) {
        const vrp = v[r][p];
        const vrq = v[r][q];
        v[r][p] = c * vrp - s * vrq;
        v[r][q] = s * vrp + c * vrq;
      }
    }

    const result = [
      { value: a[0][0], vector: [v[0][0], v[1][0], v[2][0]] },
      { value: a[1][1], vector: [v[0][1], v[1][1], v[2][1]] },
      { value: a[2][2], vector: [v[0][2], v[1][2], v[2][2]] },
    ];
    result.sort((left, right) => right.value - left.value);
    return result;
  }

  function determinant3(m) {
    return (
      m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
      m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
      m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    );
  }

  function pcaBasis(atoms) {
    let cx = 0;
    let cy = 0;
    let cz = 0;
    for (const atom of atoms) {
      cx += atom.x;
      cy += atom.y;
      cz += atom.z;
    }
    const n = atoms.length || 1;
    cx /= n;
    cy /= n;
    cz /= n;

    const cov = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (const atom of atoms) {
      const x = atom.x - cx;
      const y = atom.y - cy;
      const z = atom.z - cz;
      cov[0][0] += x * x;
      cov[0][1] += x * y;
      cov[0][2] += x * z;
      cov[1][1] += y * y;
      cov[1][2] += y * z;
      cov[2][2] += z * z;
    }
    cov[1][0] = cov[0][1];
    cov[2][0] = cov[0][2];
    cov[2][1] = cov[1][2];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) cov[r][c] /= n;
    }

    const eigen = jacobiEigen3(cov);
    const basis = [
      [eigen[0].vector[0], eigen[1].vector[0], eigen[2].vector[0]],
      [eigen[0].vector[1], eigen[1].vector[1], eigen[2].vector[1]],
      [eigen[0].vector[2], eigen[1].vector[2], eigen[2].vector[2]],
    ];
    if (determinant3(basis) < 0) {
      for (let r = 0; r < 3; r++) basis[r][2] *= -1;
    }
    return { basis: basis, centroid: [cx, cy, cz], eigenvalues: eigen.map((item) => item.value) };
  }

  function rotateVector(x, y, z, rx, ry, rz) {
    if (rx) {
      const c = Math.cos(rx);
      const s = Math.sin(rx);
      const yy = y * c - z * s;
      const zz = y * s + z * c;
      y = yy;
      z = zz;
    }
    if (ry) {
      const c = Math.cos(ry);
      const s = Math.sin(ry);
      const xx = x * c + z * s;
      const zz = -x * s + z * c;
      x = xx;
      z = zz;
    }
    if (rz) {
      const c = Math.cos(rz);
      const s = Math.sin(rz);
      const xx = x * c - y * s;
      const yy = x * s + y * c;
      x = xx;
      y = yy;
    }
    return [x, y, z];
  }

  function prepareAtoms(atoms, options) {
    const opts = Object.assign(
      { autoOrient: true, rotateX: 0, rotateY: 0, rotateZ: 0, autoLevelZ: true },
      options || {}
    );
    if (!atoms || !atoms.length) throw new Error("No atoms are available for simulation.");

    const pca = opts.autoOrient ? pcaBasis(atoms) : null;
    const basis = pca ? pca.basis : [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const centroid = pca ? pca.centroid : [0, 0, 0];
    const rx = (Number(opts.rotateX) || 0) * Math.PI / 180;
    const ry = (Number(opts.rotateY) || 0) * Math.PI / 180;
    const rz = (Number(opts.rotateZ) || 0) * Math.PI / 180;

    const transformed = atoms.map((atom) => {
      const x0 = atom.x - centroid[0];
      const y0 = atom.y - centroid[1];
      const z0 = atom.z - centroid[2];

      // Row vector times the basis matrix: x' = x * first eigenvector, etc.
      let x = x0 * basis[0][0] + y0 * basis[1][0] + z0 * basis[2][0];
      let y = x0 * basis[0][1] + y0 * basis[1][1] + z0 * basis[2][1];
      let z = x0 * basis[0][2] + y0 * basis[1][2] + z0 * basis[2][2];
      [x, y, z] = rotateVector(x, y, z, rx, ry, rz);

      return {
        record: atom.record,
        atomName: atom.atomName,
        resName: atom.resName,
        chain: atom.chain,
        resSeq: atom.resSeq,
        altLoc: atom.altLoc,
        element: atom.element,
        r: atom.r,
        x: x,
        y: y,
        z: z,
      };
    });

    let zShift = 0;
    if (opts.autoLevelZ) {
      let minBottom = Infinity;
      for (const atom of transformed) {
        minBottom = Math.min(minBottom, atom.z - atom.r);
      }
      if (Number.isFinite(minBottom)) {
        zShift = -minBottom;
        for (const atom of transformed) atom.z += zShift;
      }
    }

    return {
      atoms: transformed,
      orientation: {
        auto: Boolean(opts.autoOrient),
        eigenvalues: pca ? pca.eigenvalues : null,
        rotateX: Number(opts.rotateX) || 0,
        rotateY: Number(opts.rotateY) || 0,
        rotateZ: Number(opts.rotateZ) || 0,
        zShift: zShift,
      },
    };
  }

  /* ------------------------------------------------------------------------
     synth-afm tip-dilation height kernel
     ------------------------------------------------------------------------ */

  function seededRandom(seed) {
    let state = (Number(seed) || 0) >>> 0;
    return function () {
      state += 0x6d2b79f5;
      let t = state;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function normalSampler(random) {
    let spare = null;
    return function () {
      if (spare !== null) {
        const value = spare;
        spare = null;
        return value;
      }
      let u = 0;
      let v = 0;
      while (u === 0) u = random();
      while (v === 0) v = random();
      const magnitude = Math.sqrt(-2 * Math.log(u));
      const angle = 2 * Math.PI * v;
      spare = magnitude * Math.sin(angle);
      return magnitude * Math.cos(angle);
    };
  }

  function simulateHeightMap(atoms, options) {
    const opts = Object.assign(
      {
        tipRadius: 20,
        pixelSize: 1.5,
        noiseLevel: 0.2,
        maxGrid: MAX_GRID_DEFAULT,
        maxAtoms: MAX_ATOMS_DEFAULT,
        seed: 1,
      },
      options || {}
    );
    if (!atoms || !atoms.length) throw new Error("No atoms are available for simulation.");
    if (atoms.length > opts.maxAtoms) {
      throw new Error(`Structure contains more than ${opts.maxAtoms.toLocaleString()} atoms.`);
    }

    const nAtoms = atoms.length;
    const xCoords = new Float64Array(nAtoms);
    const yCoords = new Float64Array(nAtoms);
    const zCoords = new Float64Array(nAtoms);
    const radii = new Float64Array(nAtoms);
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    let maxRadius = 0;

    for (let i = 0; i < nAtoms; i++) {
      const atom = atoms[i];
      xCoords[i] = atom.x;
      yCoords[i] = atom.y;
      zCoords[i] = atom.z;
      radii[i] = atom.r;
      minX = Math.min(minX, atom.x);
      maxX = Math.max(maxX, atom.x);
      minY = Math.min(minY, atom.y);
      maxY = Math.max(maxY, atom.y);
      maxRadius = Math.max(maxRadius, atom.r);
    }

    const margin = opts.tipRadius + maxRadius + 2.0;
    const side = Math.max(maxX - minX, maxY - minY) + 2 * margin;
    if (!Number.isFinite(side) || side <= 0) throw new Error("The structure has no usable spatial extent.");

    let n = Math.ceil(side / opts.pixelSize);
    n = Math.max(16, n);
    let effectivePixelSize = opts.pixelSize;
    if (n > opts.maxGrid) {
      n = opts.maxGrid;
      effectivePixelSize = side / n;
    }

    const coverage = n * effectivePixelSize;
    const x0 = (minX + maxX) / 2 - coverage / 2 + effectivePixelSize / 2;
    const y0 = (minY + maxY) / 2 - coverage / 2 + effectivePixelSize / 2;

    const sumExp = new Float64Array(n * n);
    const smoothness = SMOOTHNESS;

    for (let atomIndex = 0; atomIndex < nAtoms; atomIndex++) {
      const ax = xCoords[atomIndex];
      const ay = yCoords[atomIndex];
      const az = zCoords[atomIndex];
      const radius = radii[atomIndex];
      const eff = radius + opts.tipRadius;
      const eff2 = eff * eff;

      const ixStart = Math.max(0, Math.floor((ax - eff - x0) / effectivePixelSize));
      const ixEnd = Math.min(n - 1, Math.ceil((ax + eff - x0) / effectivePixelSize));
      const iyStart = Math.max(0, Math.floor((ay - eff - y0) / effectivePixelSize));
      const iyEnd = Math.min(n - 1, Math.ceil((ay + eff - y0) / effectivePixelSize));

      for (let iy = iyStart; iy <= iyEnd; iy++) {
        const dy = y0 + iy * effectivePixelSize - ay;
        const dy2 = dy * dy;
        const rowOffset = iy * n;
        for (let ix = ixStart; ix <= ixEnd; ix++) {
          const dx = x0 + ix * effectivePixelSize - ax;
          const d2 = dx * dx + dy2;
          if (d2 < eff2) {
            sumExp[rowOffset + ix] += Math.exp((az + Math.sqrt(eff2 - d2)) / smoothness);
          }
        }
      }
    }

    const height = new Float64Array(n * n);
    let minHeight = Infinity;
    let maxHeight = -Infinity;

    for (let i = 0; i < height.length; i++) {
      let value = 0;
      if (sumExp[i] > 0) {
        value = Math.log(sumExp[i]) * smoothness - opts.tipRadius;
        if (value < 0) value = 0;
      }
      height[i] = value;
      if (value < minHeight) minHeight = value;
      if (value > maxHeight) maxHeight = value;
    }

    if (opts.noiseLevel > 0) {
      const random = seededRandom(opts.seed);
      const normal = normalSampler(random);
      for (let i = 0; i < height.length; i++) {
        const value = height[i] + normal() * opts.noiseLevel;
        height[i] = value < 0 ? 0 : value;
      }
      // Keep the reported extrema consistent with the displayed map.
      minHeight = Infinity;
      maxHeight = -Infinity;
      for (let i = 0; i < height.length; i++) {
        if (height[i] < minHeight) minHeight = height[i];
        if (height[i] > maxHeight) maxHeight = height[i];
      }
    }

    return {
      height: height,
      width: n,
      heightPx: n,
      pixelSizeA: effectivePixelSize,
      requestedPixelSizeA: opts.pixelSize,
      fovA: coverage,
      atoms: nAtoms,
      effectiveTipRadiusA: opts.tipRadius,
      smoothness: smoothness,
      noiseA: opts.noiseLevel,
      minHeightA: minHeight,
      maxHeightA: maxHeight,
      gridCapped: n === opts.maxGrid && side / opts.pixelSize > opts.maxGrid,
    };
  }

  /* ------------------------------------------------------------------------
     A/B thermal drift
     ------------------------------------------------------------------------ */

  function interpolateSeries(series, t) {
    if (!Array.isArray(series) || !series.length) return 0;
    const max = series.length - 1;
    if (t <= 0) return series[0];
    if (t >= max) return series[max];
    const lower = Math.floor(t);
    const upper = Math.min(lower + 1, max);
    const fraction = t - lower;
    return series[lower] * (1 - fraction) + series[upper] * fraction;
  }

  function driftAt(protocolData, timeS, includeZ) {
    const t = Math.max(0, Math.min(240, Number(timeS) || 0));
    return {
      t: t,
      dxNm: interpolateSeries(protocolData.dx, t),
      dyNm: interpolateSeries(protocolData.dy, t),
      dzNm: includeZ === false ? 0 : interpolateSeries(protocolData.dz, t),
    };
  }

  function bilinear(value, n, x, y) {
    if (x < 0 || y < 0 || x > n - 1 || y > n - 1) return { value: 0, inside: false };
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    const x1 = Math.min(x0 + 1, n - 1);
    const y1 = Math.min(y0 + 1, n - 1);
    const fx = x - x0;
    const fy = y - y0;
    const a = value[y0 * n + x0];
    const b = value[y0 * n + x1];
    const c = value[y1 * n + x0];
    const d = value[y1 * n + x1];
    return {
      value: a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy,
      inside: true,
    };
  }

  function applyDrift(height, width, pixelSizeA, protocolData, durationS, options) {
    const opts = Object.assign({ includeZ: true }, options || {});
    const n = width;
    const duration = Math.max(0, Math.min(240, Number(durationS) || 0));
    const drifted = new Float64Array(n * n);
    let outOfBounds = 0;
    const field = [];

    for (let y = 0; y < n; y++) {
      const timeS = (y + 0.5) * duration / n;
      const drift = driftAt(protocolData, timeS, opts.includeZ);
      field.push(drift);
      const dxPx = drift.dxNm * 10 / pixelSizeA;
      const dyPx = drift.dyNm * 10 / pixelSizeA;
      const dzA = drift.dzNm * 10;
      for (let x = 0; x < n; x++) {
        const sx = x + dxPx;
        const sy = y + dyPx;
        const sample = bilinear(height, n, sx, sy);
        if (!sample.inside) outOfBounds++;
        drifted[y * n + x] = sample.value + dzA;
      }
    }

    const end = driftAt(protocolData, duration, opts.includeZ);
    return {
      height: drifted,
      width: n,
      end: end,
      outOfBounds: outOfBounds,
      outOfBoundsFraction: outOfBounds / (n * n),
      rowField: field,
      durationS: duration,
    };
  }

  function differenceMap(clean, drifted) {
    const output = new Float64Array(clean.length);
    for (let i = 0; i < clean.length; i++) output[i] = drifted[i] - clean[i];
    return output;
  }

  return {
    VDW_RADII: VDW_RADII,
    DEFAULT_ATOM_RADIUS: DEFAULT_ATOM_RADIUS,
    SMOOTHNESS: SMOOTHNESS,
    parseStructure: parseStructure,
    parsePDB: parsePDB,
    parseMMCIF: parseMMCIF,
    prepareAtoms: prepareAtoms,
    simulateHeightMap: simulateHeightMap,
    applyDrift: applyDrift,
    driftAt: driftAt,
    differenceMap: differenceMap,
    jacobiEigen3: jacobiEigen3,
    pcaBasis: pcaBasis,
    round: round,
  };
});
