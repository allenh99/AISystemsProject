import json
import unittest
from rest_api import RestAPI

class RestApiTest(unittest.TestCase):

    def test_no_users(self):
        database = {'users': []}
        api = RestAPI(database)
        response = api.get('/users')
        expected = {'users': []}
        self.assertDictEqual(json.loads(response), expected)

    def test_add_user(self):
        database = {'users': []}
        api = RestAPI(database)
        payload = json.dumps({'user': 'Adam'})
        response = api.post('/add', payload)
        expected = {'name': 'Adam', 'owes': {}, 'owed_by': {}, 'balance': 0.0}
        self.assertDictEqual(json.loads(response), expected)
