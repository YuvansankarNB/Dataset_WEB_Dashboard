const http = require('http');
http.get('http://localhost:5000/api/cluster', (res) => {
  let data = '';
  res.on('data', chunk => data += chunk);
  res.on('end', () => require('fs').writeFileSync('http_out.txt', data));
});
