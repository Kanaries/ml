export const LIBRARY_BINDING = '__kanaries_ml';

export type CellModule = {
  /** The cell as the body of an async function. Its line numbers match the source. */
  code: string;
  /** Library exports the cell asks for by name. `import * as` adds nothing. */
  imports: string[];
};

const IDENTIFIER = /^[A-Za-z_$][\w$]*$/;

// Comments and strings come first in the alternation, so an import inside one of them stays as it is.
const IMPORTS = new RegExp([
  /\/\*[\s\S]*?\*\/|\/\/[^\n]*/,
  /'(?:\\[\s\S]|[^'\\\n])*'|"(?:\\[\s\S]|[^"\\\n])*"|`(?:\\[\s\S]|[^`\\])*`/,
  /(?<![\w$.])import\b\s*(?:(?<clause>[^'"`;()]+?)\bfrom\s*)?(?<quote>['"])(?<module>[^'"\n]+)\k<quote>[ \t]*;?/,
].map(part => part.source).join('|'), 'g');

function readClause(clause: string): { declaration: string; names: string[] } {
  const text = clause.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, ' ').trim();
  if (/^type\b/.test(text)) throw new SyntaxError('This cell runs plain JavaScript. Remove the "import type" line.');
  const namespace = /^\*\s*as\s+([\w$]+)$/.exec(text);
  if (namespace) return { declaration: namespace[1], names: [] };
  const named = /^\{([^{}]*)\}$/.exec(text);
  if (!named) {
    throw new SyntaxError(`Cannot read "import ${text}". Use import { Clusters } from '@kanaries/ml' or import * as ml from '@kanaries/ml'.`);
  }
  const names: string[] = [];
  const bindings = named[1].split(',').map(part => part.trim()).filter(Boolean).map(part => {
    const [name, as, alias, ...rest] = part.split(/\s+/);
    if (!IDENTIFIER.test(name) || (as !== undefined && (as !== 'as' || !IDENTIFIER.test(alias ?? ''))) || rest.length) {
      throw new SyntaxError(`Cannot read "${part}" in an import. Write a name, or name as otherName.`);
    }
    names.push(name);
    return alias ? `${name}: ${alias}` : name;
  });
  return { declaration: `{ ${bindings.join(', ')} }`, names };
}

function checkModule(name: string) {
  if (name === '@kanaries/ml') return;
  if (name.startsWith('@kanaries/ml/')) {
    throw new Error(`This cell can import from '@kanaries/ml' only, not from its entry point '${name}'.`);
  }
  throw new Error(`This cell can import from '@kanaries/ml' only, not from '${name}'.`);
}

/** Turns the import statements of a cell into destructuring from an injected library object. */
export function transformImports(source: string): CellModule {
  const declarations: string[] = [];
  const imports: string[] = [];
  const body = source.replace(IMPORTS, (match, ...rest) => {
    const groups = rest.at(-1) as Record<string, string | undefined>;
    if (groups.module === undefined) return match;
    checkModule(groups.module);
    if (groups.clause !== undefined) {
      const { declaration, names } = readClause(groups.clause);
      declarations.push(`const ${declaration} = ${LIBRARY_BINDING};`);
      imports.push(...names);
    }
    // The semicolon keeps the statements around the import apart.
    return `;${match.replace(/[^\n]/g, '')}`;
  });
  // Modules are strict, and their imports are ready before the first statement.
  return { code: `'use strict'; ${declarations.join(' ')} ${body}`, imports };
}
