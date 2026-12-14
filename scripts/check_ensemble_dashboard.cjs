// Offline DOM contract check, using the actual dashboard HTML and live snapshot.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const directory = process.argv[2];
const html = fs.readFileSync(directory + '/dashboard.html', 'utf8');
const fixture = JSON.parse(fs.readFileSync(directory + '/snapshot.json', 'utf8'));
const nodes = new Map();
function element() { return {textContent:'', children:[], append(item){this.children.push(item)},replaceChildren(){this.children=[]}}; }
const context = {
  document:{getElementById(id){if (!nodes.has(id)) nodes.set(id,element());return nodes.get(id)},createElement:element},
  fetch:async()=>({json:async()=>fixture}),setInterval:()=>{},console
};
const script=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(match=>match[1]).find(code=>code.includes('const stages='));
vm.runInNewContext(script,context);
setTimeout(()=>{
  assert.equal(nodes.get('mse').textContent,'0.19841');
  assert.equal(nodes.get('ci').textContent,'0.90714');
  assert.equal(nodes.get('rows').children.length,fixture.generator_planned_fits??fixture.generator.length);
  assert(nodes.get('active').textContent.includes(fixture.status.state));
  assert(!nodes.get('time').textContent.startsWith('Refresh unavailable'));
  console.log('Dashboard live-data DOM contract passed: MSE, CI, stages and all declared generator rows.');
},20);
