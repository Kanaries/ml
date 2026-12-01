/** @type {import('ts-jest').JestConfigWithTsJest} */
module.exports = {
    preset: 'ts-jest',
    watchman: false,
    transform: {
        '^.+\\.tsx?$': ['ts-jest', {
            diagnostics: false,
            tsconfig: './config/tsconfig.cjs.json',
        }]
    },
    // The documentation's .mjs tests use the Node.js test runner.
    testMatch: ['**/__tests__/**/*.[jt]s?(x)', '**/?(*.)+(spec|test).[jt]s?(x)'],
    testPathIgnorePatterns: ['/node_modules/', 'test/', 'build/', 'workers/'],
    testEnvironment: 'node',
    setupFiles: ['<rootDir>/jest.setup.js']
};
