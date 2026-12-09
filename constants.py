import os
from collections import defaultdict
from personalized import p
import sys
import numpy as np

LARGE_INT = 9999
NEGATIVE_INT = -1
UPDATE_HOURS = [9, 13, 17, 21]  # update data only at these hours, to limit API calls

class DefaultProb(object):
    _probs = defaultdict(lambda :0, {'Charged Off' : 1.0, 'Default' : 0.86, 'Late (31-120 days)' : 0.77, 'Late (16-30 days)' : 0.59, 'In Grace Period' : 0.28, 'Does not meet the credit policy. Status:Fully Paid' : 1.0, 'Does not meet the credit policy. Status:Charged Off' : 1.0})

    def __init__(self):
        pass

    @classmethod
    def by_status(cls, status):
        return cls._probs[status]


class PathManager(object):
    data_dir = os.path.join(p.parent_dir, 'data')
    data_dir = os.path.join(p.parent_dir, 'data')
    loans_dir = os.path.join(data_dir, 'loans')
    macro_dir = os.path.join(data_dir, 'macro')
    models_dir = os.path.join(data_dir, 'models')
    plots_dir = os.path.join(data_dir, 'plots')
    out_dir = os.path.join(p.parent_dir, 'out')

    def __init__(self):
        pass

    @classmethod
    def get_dir(cls, subdir):
        return os.path.join(cls.data_dir, subdir)

    @classmethod
    def get_file(cls, file, subdir=None):
        if subdir is None:
            return os.path.join(cls.data_dir, file)
        else:
            return os.path.join(cls.data_dir, subdir, file)

paths = PathManager()

    def __init__(self, paths):
        self.paths = paths

    @staticmethod
    def _get_paths():
        paths = {'local': '/home/mshivers/lendingclub',
                 'data': '/home/mshivers/lendingclub/data',
                 'loans': '/home/mshivers/lendingclub/data/loans',
                 'macro': '/home/mshivers/lendingclub/data/macro',
                 'out': '/home/mshivers/lendingclub/out',
                 'models': '/home/mshivers/lendingclub/out/models'}
        return paths

    @staticmethod
    def get_paths(path):
        return PathManager._get_paths()[path]

    @staticmethod
    def _get_files():
        files = {}
        files['loanstat'] = '/home/mshivers/lendingclub/data/loans/loanstats'
        files['loanstat_new'] = '/home/mshivers/lendingclub/data/loans/loanstats_new'
        files['loanstat_full'] = '/home/mshivers/lendingclub/data/loans/loanstats_full'
        files['loans_new'] = '/home/mshivers/lendingclub/data/loans/loans_new'
        files['loans_by_status'] = '/home/mshivers/lendingclub/data/loans/loans_by_status'
        files['loans_new_by_status'] = '/home/mshivers/lendingclub/data/loans/loans_new_by_status'
        files['loans_reject'] = '/home/mshivers/lendingclub/data/loans/loans_reject'
        files['loans_reject_new'] = '/home/mshivers/lendingclub/data/loans/loans_reject_new'
        files['loans_reject_clean'] = '/home/mshivers/lendingclub/data/loans/loans_reject_clean'
        files['loans_clean'] = '/home/mshivers/lendingclub/data/loans/loans_clean'
        files['macro_monthly'] = '/home/mshivers/lendingclub/data/macro/macro_monthly'
        files['macro_quarterly'] = '/home/mshivers/lendingclub/data/macro/macro_quarterly'
        files['macro_yearly'] = '/home/mshivers/lendingclub/data/macro/macro_yearly'
        files['macro_daily'] = '/home/mshivers/lendingclub/data/macro/macro_daily'
        files['macro_monthly_zip'] = '/home/mshivers/lendingclub/data/macro/macro_monthly_zip'
        files['macro_quarterly_zip'] = '/home/mshivers/lendingclub/data/macro/macro_quarterly_zip'
        files['macro_yearly_zip'] = '/home/mshivers/lendingclub/data/macro/macro_yearly_zip'
        files['macro_daily_zip'] = '/home/mshivers/lendingclub/data/macro/macro_daily_zip'
        files['macro_monthly_state'] = '/home/mshivers/lendingclub/data/macro/macro_monthly_state'
        files['macro_quarterly_state'] = '/home/mshivers/lendingclub/data/macro/macro_quarterly_state'
        files['macro_yearly_state'] = '/home/mshivers/lendingclub/data/macro/macro_yearly_state'
        files['macro_daily_state'] = '/home/mshivers/lendingclub/data/macro/macro_daily_state'
        return files

    @staticmethod
    def get_files(file):
        return PathManager._get_files()[file]


class StringToConst(object):

    def __init__(self):
        self.grade_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5, 'G': 6}
        self.application_type_dict = {'INDIVIDUAL': 0, 'JOINT': 1}
        self.purpose_dict = {'debt_consolidation': 0, 'credit_card': 1, 'home_improvement': 2,
                              'other': 3, 'major_purchase': 4, 'small_business': 5, 'car': 6,
                              'medical': 7, 'moving': 8, 'vacation': 9, 'house': 10,
                              'renewable_energy': 11, 'wedding': 12, 'educational': 13}
        self.subgrade_map = {'A1': 0, 'A2': 1, 'A3': 2, 'A4': 3, 'A5': 4, 'B1': 5, 'B2': 6,
                               'B3': 7, 'B4': 8, 'B5': 9, 'C1': 10, 'C2': 11, 'C3': 12, 'C4': 13,
                               'C5': 14, 'D1': 15, 'D2': 16, 'D3': 17, 'D4': 18, 'D5': 19,
                               'E1': 20, 'E2': 21, 'E3': 22, 'E4': 23, 'E5': 24, 'F1': 25,
                               'F2': 26, 'F3': 27, 'F4': 28, 'F5': 29, 'G1': 30, 'G2': 31,
                               'G3': 32, 'G4': 33, 'G5': 34}
        self.emp_length_map = {'< 1 year': 0, '1 year': 1, '2 years': 2, '3 years': 3,
                                 '4 years': 4, '5 years': 5, '6 years': 6, '7 years': 7,
                                 '8 years': 8, '9 years': 9, '10+ years': 10, 'n/a': 11}
        self.home_map = {'RENT': 0, 'OWN': 1, 'MORTGAGE': 2, 'OTHER': 3, 'NONE': 4, 'ANY': 5}
        self.verification_status_map = {'Not Verified': 0, 'Source Verified': 1, 'Verified': 2}
        self.purpose_map = self.purpose_dict
        self.fico_range_map = {'660-664': 0, '665-669': 1, '670-674': 2, '675-679': 3,
                                 '680-684': 4, '685-689': 5, '690-694': 6, '695-699': 7,
                                 '700-704': 8, '705-709': 9, '710-714': 10, '715-719': 11,
                                 '720-724': 12, '725-729': 13, '730-734': 14, '735-739': 15,
                                 '740-744': 16, '745-749': 17, '750-754': 18, '755-759': 19,
                                 '760-764': 20, '765-769': 21, '770-774': 22, '775-779': 23,
                                 '780-784': 24, '785-789': 25, '790-794': 26, '795-799': 27,
                                 '800-804': 28, '805-809': 29, '810-814': 30, '815-819': 31,
                                 '820-824': 32, '825-829': 33, '830-834': 34, '835-839': 35,
                                 '840-844': 36, '845-849': 37}
        self.term_map = {'36 months': 0, '60 months': 1}
        self.accepted_fields = ['id', 'loanAmnt', 'term', 'intRate', 'installment', 'grade', 'subGrade', 'empLength', 'homeOwnership', 'annualInc', 'verificationStatus', 'purpose', 'zipCode', 'addrState', 'dti', 'delinq2Yrs', 'earliestCrLine', 'openAcc', 'pubRec', 'revolBal', 'revolUtil', 'totalAcc', 'initialListStatus', 'applicationType', 'totalBalExMort', 'totalBcLimit', 'totalIlHighCreditLimit', 'revolBalJoint', 'secAppEarliestCrLine', 'secAppInqLast6Mths', 'secAppMortAcc', 'secAppOpenAcc', 'secAppRevolUtil', 'secAppOpenActIl', 'secAppNumRevAccts', 'secAppChargeoffWithin12Mths', 'secAppCollections12MthsExMed', 'secAppMthsSinceLastMajorDerog', 'hardshipFlag', 'disbursementMethod', 'debtSettlementFlag', 'settlementStatus', 'settlementAmount', 'settlementPercentage', 'settlementTerm']
        self.home_map = {'RENT': 0, 'OWN': 1, 'MORTGAGE': 2, 'OTHER': 3, 'NONE': 4, 'ANY': 5}
        self.purpose_dict = defaultdict(lambda: 0)
        self.purpose_dict.update({'debt_consolidation': 0, 'credit_card': 1, 'home_improvement': 2,
                                  'other': 3, 'major_purchase': 4, 'small_business': 5, 'car': 6,
                                  'medical': 7, 'moving': 8, 'vacation': 9, 'house': 10,
                                  'renewable_energy': 11, 'wedding': 12, 'educational': 13})
        self.grade_map = defaultdict(lambda: 0)
        self.grade_map.update({'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5, 'G': 6})
        self.subgrade_map = {'A1': 0, 'A2': 1, 'A3': 2, 'A4': 3, 'A5': 4, 'B1': 5, 'B2': 6,
                               'B3': 7, 'B4': 8, 'B5': 9, 'C1': 10, 'C2': 11, 'C3': 12, 'C4': 13,
                               'C5': 14, 'D1': 15, 'D2': 16, 'D3': 17, 'D4': 18, 'D5': 19,
                               'E1': 20, 'E2': 21, 'E3': 22, 'E4': 23, 'E5': 24, 'F1': 25,
                               'F2': 26, 'F3': 27, 'F4': 28, 'F5': 29, 'G1': 30, 'G2': 31,
                               'G3': 32, 'G4': 33, 'G5': 34}
        self.income_verification = {'not verified': 0, 'source verified': 1, 'verified': 2}
        self.init_status_dict = {'w': 0, 'f': 1}
        self.application_type_dict = {'INDIVIDUAL': 0, 'JOINT': 1}

    def _convert_empLength(self, value):
        return self.emp_length_map[value]

    def _convert_homeOwnership(self, value):
        return self.home_map[value]

    def _convert_purpose(self, value):
        return self.purpose_dict[value]

    def _convert_subGrade(self, value):
        return self.subgrade_map[value]

    def _convert_inc_verification(self, value):
        return self.income_verification[value]

    def _convert_emp_length(self, value):
        return self.emp_length_map[value]

    def _convert_home_ownership(self, value):
        return self.home_map[value]

    def _convert_initialListStatus(self, value):
        return self.init_status_dict[value]

    def _convert_verification_status(self, value):
        return self.verification_status_map[value]

    def _convert_addrZip(self, value):
        return int(value)

    def _convert_fico_range(self, value):
        return self.fico_range_map[value]

    def _convert_term(self, value):
        return self.term_map[value]

    def convert(self, field, value):
        if field == 'grade':
            return self.grade_map[value]
        elif field == 'subGrade':
            return self._convert_subGrade(value)
        elif field == 'term':
            return self._convert_term(value)
        elif field == 'empLength':
            return self._convert_empLength(value)
        elif field == 'homeOwnership':
            return self._convert_homeOwnership(value)
        elif field == 'verificationStatus':
            return self._convert_verification_status(value)
        elif field == 'purpose':
            value = value.replace(' ', '_').upper()
            if value in self.purpose_dict.keys():
                return self.purpose_dict[value]
        elif field == 'applicationType':
            value = value.replace(' ', '_').upper()
            if value in self.application_type_dict.keys():
                return self.application_type_dict[value]
        elif field == 'grade':
            return self.grade_map[value]
        elif field == 'subGrade':
            return self._convert_subGrade(value)
        elif field == 'isIncV':
            return self._convert_inc_verification(value)
        elif field == 'initialListStatus':
            return self._convert_initialListStatus(value)
        elif field == 'empLength':
            return self._convert_empLength(value)
        elif field == 'ficoRange':
            return self._convert_fico_range(value)
        elif field == 'term':
            return self._convert_term(value)
        elif field == 'addrZip':
            return self._convert_addrZip(value)
        else:
            return value

    @staticmethod
    def convert_func(field):
        conv = StringToConst()
        funcs = {'grade': conv._convert_grade, 'subGrade': conv._convert_subGrade,
                  'term': conv._convert_term, 'empLength': conv._convert_empLength,
                  'homeOwnership': conv._convert_homeOwnership,
                  'verificationStatus': conv._convert_verification_status,
                  'purpose': conv._convert_purpose, 'applicationType': conv._convert_application_type,
                  'ficoRange': conv._convert_fico_range}
        return funcs[field]

    def convert_func(self, field):
        conv = StringToConst()
        funcs = {'grade': lambda value: self.grade_map[value], 'subGrade': lambda value: self.subgrade_map[value], 'term': lambda value: self.term_map[value], 'empLength': lambda value: self.emp_length_map[value], 'homeOwnership': lambda value: self.home_map[value], 'verificationStatus': lambda value: self.verification_status_map[value], 'purpose': lambda value: self.purpose_dict[value], 'applicationType': lambda value: self.application_type_dict[value], 'ficoRange': lambda value: self.fico_range_map[value]}
        return funcs[field]

class color:
     PURPLE = '\033[95m'
     CYAN = '\033[96m'
     DARKCYAN = '\033[36m'
     BLUE = '\033[94m'
     GREEN = '\033[92m'
     YELLOW = '\033[93m'
     RED = '\033[91m'
     BOLD = '\033[1m'
     UNDERLINE = '\033[4m'
     END = '\033[0m'
