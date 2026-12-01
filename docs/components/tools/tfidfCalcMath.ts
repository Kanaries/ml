export function parseDocumentsInput(text: string): string[] {
  return text.split(/\r\n?|\n/).map(line => line.trim()).filter(Boolean);
}

export function cosineSimilarityDense(a: number[], b: number[]): number {
  if (a.length !== b.length) throw new Error('Cosine similarity requires equal vector lengths.');
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] ** 2;
    normB += b[i] ** 2;
  }
  if (!normA || !normB) return 0;
  return Math.max(-1, Math.min(1, dot / Math.sqrt(normA * normB)));
}

export function computeCosineSimilarityMatrix(matrix: number[][]): number[][] {
  const result = matrix.map(() => new Array<number>(matrix.length));
  for (let i = 0; i < matrix.length; i++) {
    result[i][i] = matrix[i].some(value => value !== 0) ? 1 : 0;
    for (let j = 0; j < i; j++) {
      const similarity = Math.max(0, cosineSimilarityDense(matrix[i], matrix[j]));
      result[i][j] = result[j][i] = similarity;
    }
  }
  return result;
}

export function rankTopTermsPerDocument(matrix: number[][], terms: string[], topN = 10) {
  return matrix.map(row => row.flatMap((weight, i) => weight > 0 ? [{ term: terms[i], weight }] : [])
    .sort((a, b) => b.weight - a.weight).slice(0, Math.max(0, topN)));
}

export function rankCorpusTerms(matrix: number[][], terms: string[], idf: number[], topN = 10) {
  return terms.map((term, index) => {
    let docFreq = 0;
    let maxTfidf = 0;
    for (const row of matrix) {
      if (row[index] > 0) docFreq++;
      maxTfidf = Math.max(maxTfidf, row[index]);
    }
    return { term, idf: idf[index], maxTfidf, docFreq };
  }).sort((a, b) => b.maxTfidf - a.maxTfidf).slice(0, Math.max(0, topN));
}

export function rankQueryAgainstCorpus(queryVec: number[], docMatrix: number[][]) {
  return docMatrix.map((row, docIndex) => ({ docIndex, similarity: cosineSimilarityDense(queryVec, row) }))
    .sort((a, b) => b.similarity - a.similarity);
}
