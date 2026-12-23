/** Dense real matrices, indexed as [row][column]. Readonly inputs are accepted. */
export type MatrixInput = readonly (readonly number[])[];
export type VectorInput = readonly number[];
/** Axis 0 reduces/joins rows; axis 1 reduces/joins columns. */
export type Axis = 0 | 1;
export type Shape = [rows: number, columns: number];
