import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';
import { pathToFileURL } from 'node:url';
import { DOCS_ROOT, loadEngine } from './loadEngine.mjs';

const FAMILY = 'components/demo/families/runnable';
const entry = process.env.KANARIES_ML_ENTRY;
const library = await import(entry ? pathToFileURL(path.resolve(entry)).href : '@kanaries/ml');
const demos = JSON.parse(await fs.readFile(path.join(DOCS_ROOT, FAMILY, 'demos.json'), 'utf8'));
const { getSnippets } = await loadEngine(`${FAMILY}/shared.ts`);
const { createConsole, execute } = await loadEngine(`${FAMILY}/execute.ts`);
const { transformImports } = await loadEngine(`${FAMILY}/transform.ts`);
const { formatArguments, formatNumber, formatValue } = await loadEngine(`${FAMILY}/format.ts`);

// The worker stops a cell after 5 seconds. A phone is several times slower than this machine.
/** A snippet takes well under a second. The limit leaves room for a slow CI machine that runs other tests at the same time. */
const BUDGET_MS = 4000;

async function run(source, target = library) {
  const lines = [];
  const outcome = await execute(source, target, createConsole(target, line => lines.push(line)));
  return { ...outcome, lines, text: lines.map(line => line.text).join('\n') };
}

for (const { id } of demos) {
  const snippets = getSnippets(id);
  test(`${id} has one to three examples`, () => {
    assert.ok(snippets?.length >= 1 && snippets.length <= 3);
  });
  for (const { label, note, code } of snippets ?? []) {
    test(`${id}: "${label}" runs and prints clean output`, async () => {
      assert.ok(note, 'needs a note');
      assert.match(code, /^import \{[^}]+\} from '@kanaries\/ml';\n/);
      const { error, text, lines, ms } = await run(code);
      assert.equal(error, null);
      assert.ok(text.trim(), 'printed nothing');
      assert.doesNotMatch(text, /\b(NaN|undefined|Infinity)\b|\[object |\[This value/);
      assert.ok(!lines.some(line => line.level === 'note'), 'output was cut off');
      assert.ok(ms < BUDGET_MS, `took ${Math.round(ms)} ms`);
      // The examples state comparisons with an exact answer. None may turn out false.
      assert.doesNotMatch(text, /(equal|same|brute)\b[^\n]*: false/i);
    });
  }
}

test('the tree examples find the neighbors of a full scan', async () => {
  for (const id of ['kd-tree', 'ball-tree']) {
    const [compare] = getSnippets(id);
    assert.match((await run(compare.code)).text, /Same 5 neighbors for 300 of 300 queries/, id);
  }
  const { text } = await run(getSnippets('kd-tree').find(snippet => snippet.label.includes('radius')).code);
  const counts = [...text.matchAll(/finds (\d+) points, a scan (\d+)/g)];
  assert.equal(counts.length, 3);
  for (const [, tree, scan] of counts) assert.equal(tree, scan);
});

test('a loaded model predicts the same as the saved one', async () => {
  const outputs = await Promise.all(getSnippets('model-serialization').map(({ code }) => run(code)));
  assert.match(outputs[0].text, /All 200 predictions equal: true/);
  assert.equal(outputs[1].text.match(/equal predictions: true/g)?.length, 3);
});

test('the chain gets more label pairs right than independent models', async () => {
  const { text } = await run(getSnippets('classifier-chain')[0].code);
  const score = name => Number(new RegExp(`^${name}, both labels right: ([\\d.]+)`, 'm').exec(text)[1]);
  assert.ok(score('chain') > score('independent') + 0.02, text);
});

test('the transform supports named imports, aliases and namespaces', () => {
  const { code, imports } = transformImports("import { Algebra, KMath as K } from '@kanaries/ml';\nimport * as ml from \"@kanaries/ml\"\nlog(1);\n");
  assert.deepEqual(imports, ['Algebra', 'KMath']);
  assert.ok(code.includes('const { Algebra, KMath: K } = __kanaries_ml;'));
  assert.ok(code.includes('const ml = __kanaries_ml;'));
  assert.ok(!/\bimport\b/.test(code));
});

test('the transform keeps line numbers and moves imports to the front', async () => {
  const source = "log(Algebra);\nimport {\n  Algebra,\n} from '@kanaries/ml';\nlog(2);";
  const { code } = transformImports(source);
  assert.equal(code.split('\n').length, source.split('\n').length);
  assert.equal(code.split('\n')[4].trim(), 'log(2);');
  const { error, text } = await run("console.log(typeof Algebra.det);\nimport { Algebra } from '@kanaries/ml';");
  assert.equal(error, null);
  assert.equal(text, 'function');
  const apart = await run("const f = () => 1\nimport { Algebra } from '@kanaries/ml'\n(() => console.log('ran'))()");
  assert.equal(apart.text, 'ran', 'removing an import must not join the statements around it');
});

test('a singular system in the algebra example is explained', async () => {
  const code = getSnippets('algebra-cell')[0].code.replace('[-3, -1, 2]', '[4, 2, -2]');
  assert.match((await run(code)).error, /A is singular/);
});

test('the transform leaves comments, strings and other words alone', () => {
  for (const source of [
    "// import { A } from 'lodash';", "/* import { A } from 'lodash'; */", '`import { A } from "lodash"`',
    '"import { A } from \'lodash\'"', 'const important = 1; const from = 2;', "object.import('x');",
  ]) assert.ok(transformImports(source).code.endsWith(source), source);
});

test('the transform explains imports it does not support', () => {
  assert.throws(() => transformImports("import _ from 'lodash';"), /only, not from 'lodash'/);
  assert.throws(() => transformImports("import 'lodash';"), /only, not from 'lodash'/);
  assert.throws(() => transformImports("import { solve } from '@kanaries/ml/matrix';"), /entry point '@kanaries\/ml\/matrix'/);
  assert.throws(() => transformImports("import ml from '@kanaries/ml';"), /import \* as ml/);
  assert.throws(() => transformImports("import type { X } from '@kanaries/ml';"), /plain JavaScript/);
  assert.throws(() => transformImports("import { A as } from '@kanaries/ml';"), /Cannot read "A as"/);
});

test('a cell reports a missing export instead of passing undefined on', async () => {
  const stub = { Clusters: { KMeans: class {} } };
  assert.match((await run("import { Nothing } from '@kanaries/ml';", stub)).error, /no export named "Nothing"\.$/);
  assert.match((await run("import { KMeans } from '@kanaries/ml';", stub)).error, /Import Clusters and use Clusters\.KMeans/);
});

test('a cell returns errors, awaits promises and keeps the output before an error', async () => {
  const failed = await run("console.log('before');\nthrow new RangeError('too far');");
  assert.equal(failed.error, 'RangeError: too far');
  assert.equal(failed.text, 'before');
  assert.ok(failed.ms >= 0);
  assert.match((await run('const = 1;')).error, /^SyntaxError: /);
  assert.match((await run('missing();')).error, /^ReferenceError: missing/);
  assert.match((await run('undeclared = 1;')).error, /^ReferenceError: /, 'cells are strict, like modules');
  assert.equal((await run("throw { code: 7 };")).error, 'Thrown: { code: 7 }');
  assert.equal((await run('console.log(await Promise.resolve(3));')).text, '3');
});

test('the console keeps the level of a message and cuts long output with a notice', async () => {
  const { lines } = await run("console.log('a'); console.warn('b'); console.error('c');");
  assert.deepEqual(lines, [{ level: 'log', text: 'a' }, { level: 'warn', text: 'b' }, { level: 'error', text: 'c' }]);
  const many = await run('for (let i = 0; i < 100000; i++) console.log(i);');
  assert.equal(many.lines.at(-1).level, 'note');
  assert.ok(many.lines.length < 400);
  const long = await run("console.log('x'.repeat(1e6)); console.log('hidden');");
  assert.equal(long.lines.length, 2);
  assert.ok(long.lines[0].text.length <= 20000);
  assert.match(long.lines[1].text, /cut off/);
});

test('numbers are rounded without hiding small or large ones', () => {
  for (const [value, text] of [
    [0.1 + 0.2, '0.3'], [-0, '0'], [42, '42'], [1 / 3, '0.333333'], [123456.789, '123456.79'], [1.23456789e-7, '1.23457e-7'],
    [-2.5, '-2.5'], [NaN, 'NaN'], [-Infinity, '-Infinity'], [1e21, '1e+21'],
  ]) assert.equal(formatNumber(value), text);
});

test('matrices print one aligned row per line', () => {
  assert.equal(formatValue([[1, -0.5], [10, 2]]), '[[ 1.0, -0.5],\n [10.0,  2.0]]');
  assert.equal(formatValue([[1, 2], [3, 40]]), '[[1,  2],\n [3, 40]]');
  assert.match(formatValue([[1, 1e-9], [2, 3]]), /1e-9/, 'a small value does not become zero');
  const long = formatValue(Array.from({ length: 1000 }, () => new Array(500).fill(0)));
  assert.match(long, /\.\.\. 480 more\]/);
  assert.match(long, /\.\.\. 980 more rows\]$/);
  assert.equal(formatArguments(['A:', [[1, 2], [3, 4]]]), 'A:\n[[1, 2],\n [3, 4]]');
  assert.equal(formatValue({ a: [[1, 2], [3, 4]] }), '{\n  a: [[1, 2],\n      [3, 4]]\n}');
});

test('the formatter handles the other values a cell can print', () => {
  const circular = { name: 'loop' };
  circular.self = circular;
  const shared = [1];
  class Point { constructor() { this.x = 1; } }
  for (const [value, text] of [
    [[1, 'a', null, undefined, true], "[1, 'a', null, undefined, true]"],
    [[], '[]'], [{}, '{}'], [[[1], [2, 3]], '[[1], [2, 3]]'],
    [new Float64Array([1, 0.5]), 'Float64Array(2) [1, 0.5]'],
    [new Map([['a', 1]]), "Map(1) { 'a' => 1 }"], [new Set([1, 2]), 'Set(2) [1, 2]'],
    [circular, "{ name: 'loop', self: [Circular] }"], [[shared, shared], '[[1],\n [1]]'],
    [new Point(), 'Point { x: 1 }'], [Object.create(null), '{}'], [{ 'a-b': 1n }, "{ 'a-b': 1n }"],
    [new Error('no'), 'Error: no'], [/a/g, '/a/g'], [Math.max, '[Function max]'], [Symbol('s'), 'Symbol(s)'],
    [{ get bad() { throw new Error('no'); } }, '{ bad: [Throws no] }'],
    [new Date(0), '1970-01-01T00:00:00.000Z'],
    [{ a: { b: { c: { d: { e: { f: 1 } } } } } }, '{ a: { b: { c: { d: { e: [Object] } } } } }'],
  ]) assert.equal(formatValue(value), text);
  assert.match(formatValue(Array.from({ length: 5000 }, (_, index) => index)), /99, \.\.\. 4900 more\]$/);
  assert.equal(formatArguments(['text', 1, { a: 'b' }]), "text 1 { a: 'b' }");
  const hostile = new Proxy({}, { getPrototypeOf() { throw new Error('no'); } });
  assert.equal(formatArguments([hostile]), '[This value cannot be printed]');
  // Wide and deep values stop at a fixed amount of work.
  const wide = depth => depth ? Array.from({ length: 100 }, () => wide(depth - 1)) : 'x';
  assert.ok(formatValue(wide(3)).length < 200_000);
});

test('library models print their public name and their parameters', async () => {
  const { text } = await run("import { Clusters } from '@kanaries/ml';\nconsole.log(new Clusters.KMeans(), Clusters.KMeans);");
  assert.match(text, /^KMeans \{/);
  assert.match(text, /\[Function KMeans\]$/);
});

test('the usual console methods work in a cell', async () => {
  const { error, text } = await run("console.time('fit'); console.group('step'); console.count(); console.assert(true, 'no'); console.assert(false, 'yes'); console.groupEnd(); console.timeEnd('fit');");
  assert.equal(error, null);
  assert.match(text, /^step\ndefault: 1\nAssertion failed yes\nfit: [\d.]+ ms$/);
});
