const express=require('express');
const {exec}=require('child_process');
const cors=require('cors');
const path=require('path');

const app=express(); 
app.use(cors());
app.use(express.static(path.join(__dirname, '../frontend')));

const runPython = (scriptName, args, res) => {
    const scriptPath = path.join(__dirname, '../ml', scriptName);
    const argStr = args.map(a => `"${a}"`).join(' ');
    exec(`python "${scriptPath}" ${argStr}`, (e, o) => {
        try { res.json(JSON.parse(o)); } 
        catch(err) { res.status(500).json({error: "Failed", o, e: e?e.message:null}); }
    });
};

app.get('/api/columns', (req, res) => runPython('columns.py', [], res));
app.get('/api/data', (req, res) => runPython('data.py', [req.query.x, req.query.y], res));
app.get('/api/cluster', (req, res) => runPython('kmeans_cluster.py', [], res));
app.get('/api/regression', (req, res) => 
    runPython('regression.py', [req.query.period || 0], res)
);
app.get('/api/anomaly', (req, res) => runPython('anomaly.py', [], res));
app.get('/api/ocr', (req, res) => 
    runPython('ocr_model.py', [req.query.text || ""], res)
);

app.get('/api/llm', (req, res) => {
    const q = req.query.q || '';
    runPython('nlp_chat.py', [q], res);
});

app.use((req, res) => res.sendFile(path.join(__dirname, '../frontend/index.html')));

app.listen(5000,()=>console.log("Server running on http://localhost:5000"));
