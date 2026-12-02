import { byteWidth, count, DType, Storage } from "../graph/tensor.js";
import { demand } from "../graph/wire.js";
import { MatrixLayout, offset } from "./layout.js";

export const COLUMN_TILE = 16;

export function packedElements(layout: MatrixLayout): number {
  return layout.k * Math.min(layout.n, COLUMN_TILE);
}

export function packedMatmul(a: Storage, b: Storage, dtype: DType, layout: MatrixLayout, scratch: ArrayBuffer,
  write: (index: number, value: number) => void): number {
  const { blocks, m, n, k } = layout;
  const capacity = packedElements(layout);
  demand(capacity * byteWidth(dtype) <= scratch.byteLength, "PLAN", "矩阵打包所需的暂存区不足");
  const packed = dtype === "f32" ? new Float32Array(scratch, 0, capacity) : new Float64Array(scratch, 0, capacity);
  const batches = count(blocks);
  let visits = 0;
  for (let batch = 0; batch < batches; batch++) {
    const left = offset(batch, blocks, layout.left);
    const right = offset(batch, blocks, layout.right);
    const output = batch * m * n;
    for (let first = 0; first < n; first += COLUMN_TILE) {
      const columns = Math.min(n - first, COLUMN_TILE);
      for (let p = 0; p < k; p++) {
        for (let j = 0; j < columns; j++) {
          packed[j * k + p] = b[right + p * n + first + j];
        }
      }
      visits += columns * k;
      for (let i = 0; i < m; i++) {
        const row = left + i * k;
        for (let j = 0; j < columns; j++) {
          let total = 0;
          for (let p = 0; p < k; p++) {
            total += a[row + p] * packed[j * k + p];
          }
          write(output + i * n + first + j, total);
        }
        visits += columns * k;
      }
    }
  }
  return visits;
}

/**
 * 把一个稠密的 k×n 右侧物理块按与 packedMatmul 完全相同的列分块排列打包到
 * 全长制品中。第 t 个列块（首列 first=t*COLUMN_TILE，宽度 columns）在制品中的
 * 元素起点为 first*k，块内仍为 packed[j*k+p]。因此制品总元素数恰为 k*n，
 * 只是把内核逐块使用的暂存映像首尾相接。
 */
export function packBlock(source: Storage, base: number, k: number, n: number, dtype: DType,
  target?: ArrayBuffer): ArrayBuffer {
  const elements = k * n;
  const buffer = target ?? new ArrayBuffer(elements * byteWidth(dtype));
  demand(buffer.byteLength >= elements * byteWidth(dtype), "PLAN", "投影制品容量不足");
  const packed = dtype === "f32" ? new Float32Array(buffer, 0, elements) : new Float64Array(buffer, 0, elements);
  for (let first = 0; first < n; first += COLUMN_TILE) {
    const columns = Math.min(n - first, COLUMN_TILE);
    for (let p = 0; p < k; p++) {
      for (let j = 0; j < columns; j++) {
        packed[first * k + j * k + p] = source[base + p * n + first + j];
      }
    }
  }
  return buffer;
}

/**
 * 使用已持久化/驻留的完整打包块执行矩阵乘。算术顺序与 packedMatmul 的计算段
 * 逐字一致（同样按 i、j、p 顺序累加，写入同一位置），只是不再做打包访问。
 * `blockPacks` 把每个输出批的平坦下标映射到该批实际读取的物理块制品。
 */
export function packedMatmulFromBlocks(a: Storage, layout: MatrixLayout,
  blockPacks: ReadonlyMap<number, Storage>,
  write: (index: number, value: number) => void): number {
  const { blocks, m, n, k } = layout;
  const batches = count(blocks);
  let computeVisits = 0;
  for (let batch = 0; batch < batches; batch++) {
    const left = offset(batch, blocks, layout.left);
    const packed = blockPacks.get(batch);
    demand(packed !== undefined && packed.length >= k * n, "PLAN", `批 ${batch} 的投影打包制品缺失或容量不足`);
    const output = batch * m * n;
    for (let first = 0; first < n; first += COLUMN_TILE) {
      const columns = Math.min(n - first, COLUMN_TILE);
      for (let i = 0; i < m; i++) {
        const row = left + i * k;
        for (let j = 0; j < columns; j++) {
          let total = 0;
          for (let p = 0; p < k; p++) {
            total += a[row + p] * packed[first * k + j * k + p];
          }
          write(output + i * n + first + j, total);
        }
        computeVisits += columns * k;
      }
    }
  }
  return computeVisits;
}
