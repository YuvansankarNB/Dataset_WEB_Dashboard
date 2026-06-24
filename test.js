const cp = require('child_process');
const fs = require('fs');
try {
  let out = cp.execSync('python ml/kmeans_cluster.py').toString();
  fs.writeFileSync('output.txt', out);
} catch(e) {
  fs.writeFileSync('output.txt', e.toString() + (e.stdout ? e.stdout.toString() : '') + (e.stderr ? e.stderr.toString() : ''));
}
