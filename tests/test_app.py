import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app import app, load_models
from prepare import clean
from model import encode

class Tests(unittest.TestCase):
    def test_preprocess(self):
        self.assertEqual(clean('  WEATHER!! Report? '),'weather report')
        self.assertEqual(len(encode('weather report',{'weather':2})),24)

    def test_home(self):
        with app.test_client() as c:
            result=c.get('/')
            self.assertEqual(result.status_code,200)
            self.assertIn(b'AgroQuery',result.data)

    def test_predict_both(self):
        with app.test_client() as c:
            res=c.post('/predict',json={'text':'weather forecast for tomorrow','model':'both'})
            self.assertEqual(res.status_code,200,res.json)
            self.assertEqual(len(res.json['results']),2)
            for r in res.json['results']:
                self.assertAlmostEqual(sum(s['score'] for s in r['scores']),1,places=5)
                self.assertEqual(len(r['scores']),8)
                self.assertIn(r['prediction'],load_models()[0]['labels'])

    def test_validation(self):
        with app.test_client() as c:
            self.assertEqual(c.post('/predict',json={'text':'','model':'both'}).status_code,400)
            self.assertEqual(c.post('/predict',json={'text':'test query','model':'fake'}).status_code,400)

    def test_charts(self):
        with app.test_client() as c:
            with c.get('/charts/comparison.png') as response:
                self.assertEqual(response.status_code,200)
            self.assertEqual(c.get('/charts/not-real.png').status_code,404)

if __name__=='__main__': unittest.main()
