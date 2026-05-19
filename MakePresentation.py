from pptx import Presentation
from pptx.util import Inches

basePresName = 'base.pptx'

###
# basePres has two layouts:
# - [0] = Title, id - 11, field - text
# - [1] = figureComparison:
#         Title, id - 12, field - text
#         LeftImageTitle, id - 13, field - text
#         RightImageTitle, id - 14, field - text
#
# Currently only the title slide and a comparison slide are allowed, to add a new slide I would recommend:
#- creating a new slide template in the base.pptx (images shouldn't be included,
#       but the exact desired position should be recorded in the form [left, top, width, height])
#- creating a new class for that slide time like ComparisonSlide() with the image positions included
#- adding a new input parameter for MakePres for a list of the new slide type and then also iterating over that
###


def MakePres(comparisonSlideList, PresentationName, outputDirectory):
    prs = Presentation(basePresName)
    # first we make the title slide
    titleSlide = prs.slides.add_slide(prs.slide_layouts[0])
    titleSlide.placeholders[11].text = PresentationName
    for comparisonSlide in comparisonSlideList:
        addComparisonSlide(comparisonSlide, prs)
    saveName = outputDirectory + '\\' + PresentationName + '.pptx'.replace(' ', '_')
    prs.save(saveName)


def addComparisonSlide(comparisonSlide, prs):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.placeholders[12].text = comparisonSlide.title
    if comparisonSlide.leftTitle and comparisonSlide.leftImagePath:
        # we allow for slides where one part of the comparison is missing
        # skipping the left image if so
        slide.placeholders[13].text = comparisonSlide.leftTitle
        slide.shapes.add_picture(comparisonSlide.leftImagePath, comparisonSlide.leftImagePosition[0],
                                 comparisonSlide.leftImagePosition[1],width=comparisonSlide.leftImagePosition[2],
                                 height=comparisonSlide.leftImagePosition[3])
    slide.placeholders[14].text = comparisonSlide.rightTitle
    slide.shapes.add_picture(comparisonSlide.rightImagePath, comparisonSlide.rightImagePosition[0],
                             comparisonSlide.rightImagePosition[1], width=comparisonSlide.rightImagePosition[2],
                             height=comparisonSlide.rightImagePosition[3])

class comparisonSlide():
    # this functions as a struct, providing a readable object that defines what is in a comparisonSlide
    # leftImagePath and leftTitle may be left out if there was no second image to compare
    leftImagePosition = [Inches(0.33), Inches(3.08), Inches(4.5), Inches(3.15)]
    rightImagePosition = [Inches(5.2), Inches(3.08), Inches(4.5), Inches(3.15)]
    def __init__(self, title, rightImagePath, rightTitle, leftImagePath='', leftTitle=''):
        self.title = title
        self.leftImagePath = leftImagePath
        self.rightImagePath = rightImagePath
        self.leftTitle = leftTitle
        self.rightTitle = rightTitle


if __name__ == "__main__":
    import os
    title = 'This is a test Presentation'
    slide1 = comparisonSlide('first slide','testFiles\\CUTERight.jpg', 'this one is cute', 'testFiles\\CUTELeft.jpg',  'so is this one')
    slide2 = comparisonSlide('second slide', 'testFiles\\CUTERight.jpg', 'cuteness right',  'testFiles\\CUTELeft.jpg', 'cuteness left')
    if os.path.isfile('testFiles\\' + title + '.pptx'):
        os.remove('testFiles\\' + title + '.pptx')
    MakePres([slide1, slide2], title)