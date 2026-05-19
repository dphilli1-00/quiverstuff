import unittest
import pytest
from qsmysql import get_qsmysql


""" 
A simple set of unit tests for our internal mysql interface class.
It only tests basic read-only functionality, writing to the database
will be tested elsewhere """
class TestQSMySQL(unittest.TestCase):
    # Test Cases
    def test_get_qsmysql(self):
        q = get_qsmysql(schema='optodb', instance='prod')
        
    def test_simple_query(self):
        q = get_qsmysql(schema='optodb', instance='prod')
        result = q.query('select count(*) from person')
        self.assertIsInstance(result, list)
        self.assertIsInstance(result[0], tuple)
        self.assertGreater(result[0][0], 10)
        
    def test_dict_cursor(self):
        q = get_qsmysql(schema='optodb', instance='prod')
        d = q.dict_cursor
        d.execute('select count(*) from person')
        result = d.fetchall()
        self.assertIsInstance(result, list)
        self.assertIsInstance(result[0], dict)
        self.assertIn('count(*)', result[0])
        self.assertGreater(result[0]['count(*)'], 10)

    def test_select_method(self):
        q = get_qsmysql(schema='optodb', instance='prod')
        fields = ['a.analysis_id', 'ep.experiment_parameter_type_id', 'ep.parameter_value', 'ept.name']
        tables = ['experiment x','experiment_parameter ep','analysis a', 'experiment_parameter_type ept']
        joins = ['x.experiment_id = ep.experiment_id','x.experiment_id = a.experiment_id', 'ep.experiment_parameter_type_id = ept.experiment_parameter_type_id']
        where_data = {'x.experiment_id' : 229288}
        order_data = {'ep.experiment_parameter_type_id': 'ASC'}

        all_rows = q.select(
            fields=fields,
            tables=tables,
            joins=joins,
            where_data=where_data,
            order_data=order_data
        )
        self.assertIsInstance(all_rows, list)
        self.assertIsInstance(all_rows[0], tuple)
        self.assertEqual(len(all_rows), 94) # unlikely that this would change unless we do a deep clean
        self.assertEqual(len(all_rows[0]), 4)
        experiment_parameter_type_ids = [row[1] for row in all_rows]
        self.assertTrue(sorted(experiment_parameter_type_ids) == experiment_parameter_type_ids)

    def test_get_object_id(self):
        q = get_qsmysql(schema='optodb', instance='prod')
        id = q.get_object_id(
            table='experiment_parameter_type',
            value='cellId',
            must_exist=False
        )
        self.assertIsInstance(id, int)
        self.assertEqual(id, 161)

        with pytest.raises(Exception) as excInfo:
            id = q.get_object_id(
                table='experiment_parameter_type',
                value='PrettySureTheyWontHaveThisOne',
                must_exist=True
            )


if __name__ == '__main__':
    unittest.main()
